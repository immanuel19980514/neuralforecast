import json
import logging
import math
import shlex
import shutil
import subprocess
from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from neuralforecast import NeuralForecast, register_loss
from neuralforecast.losses.pytorch import BasePointLoss
from neuralforecast.models import TimeMixer
from pytorch_lightning.loggers import CSVLogger


def _strip_json_comments(text):
    """去掉 // 与 /* */ 注释，字符串内的内容保持不变。"""
    result = []
    index = 0
    length = len(text)
    in_string = False
    escaped = False
    while index < length:
        char = text[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < length:
            following = text[index + 1]
            if following == "/":
                while index < length and text[index] not in "\r\n":
                    index += 1
                continue
            if following == "*":
                index += 2
                while index + 1 < length and not (
                    text[index] == "*" and text[index + 1] == "/"
                ):
                    index += 1
                index += 2
                continue
        result.append(char)
        index += 1
    return "".join(result)


def load_config(config_path):
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = json.loads(_strip_json_comments(f.read()))
    config["_config_dir"] = config_path.parent
    target = config["features"]["target"]
    if target not in config["features"]["channels"]:
        raise ValueError(f"目标通道 {target!r} 不在 features.channels 中")
    return config


def utc_today():
    """统一使用 UTC 日期，避免本地时区与数据/日志时区不一致。"""
    return pd.Timestamp.now(tz="UTC").date()


def output_paths(config):
    root = config["_config_dir"]
    configured = config["paths"]
    return {
        "checkpoint_dir": (root / configured["checkpoint_dir"]).resolve(),
        "logs_dir": (root / configured["logs_dir"]).resolve(),
        "figure_dir": (root / configured["figure_dir"]).resolve(),
        "database": (root / configured["database"]).resolve(),
    }


def setup_logging(config, timeframe, operation):
    """
    设置日志记录器

    :param config: 配置文件
    :param timeframe: 周期 5min、15min、30min、1h、4h、1d、1w
    :param operation: 操作类型，fit、predict
    """
    logs_dir = output_paths(config)["logs_dir"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    now = pd.Timestamp.now(tz="UTC")
    log_file = logs_dir / f"{operation}_{timeframe}_{now.strftime('%Y%m%d')}.log"

    level_name = str(config.get("logging", {}).get("level", "INFO")).upper()
    level = getattr(logging, level_name, None)
    if not isinstance(level, int):
        raise ValueError(f"未知日志级别: {level_name}")

    logger_id = now.strftime("%Y%m%d_%H%M%S_%f")
    logger = logging.getLogger(f"timemixer.{operation}.{timeframe}.{logger_id}")
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.info("日志文件: %s", log_file)
    return logger


def close_logging(logger):
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)


class StepTimer:
    """采集关键步骤耗时，便于评估性能。"""

    def __init__(self, logger):
        self.logger = logger
        self.started = perf_counter()
        self.last = self.started
        self.timings = {}

    def mark(self, label):
        now = perf_counter()
        elapsed = now - self.last
        self.timings[label] = round(elapsed, 3)
        self.logger.info(
            "耗时 %-16s %8.2f 秒（累计 %.2f 秒）", label, elapsed, now - self.started
        )
        self.last = now
        return elapsed

    def finish(self):
        total = perf_counter() - self.started
        self.timings["total"] = round(total, 3)
        self.logger.info("耗时 %-16s %8.2f 秒", "总计", total)
        return self.timings


def pair_slug(config):
    return config["pair"].replace("/", "_").replace(":", "_")


def channel_id(config, channel):
    return f"{pair_slug(config)}_{channel}"


def channel_ids(config):
    return [channel_id(config, channel) for channel in config["features"]["channels"]]


def feather_path(config, timeframe):
    '''
    获取 K 线数据文件路径
    '''
    data_dir = Path(config["freqtrade"]["data_dir"])
    suffix = config["freqtrade"].get("trading_mode", "futures")
    return data_dir / f"{pair_slug(config)}-{timeframe}-{suffix}.feather"


def _expected_last_open(now, freq):
    delta = pd.Timedelta(freq)
    return now.floor(freq) - delta


def download_days(config, timeframe):
    """freqtrade 只支持按天下载，这里把目标 K 线根数换算成天数（向上取整）。"""
    tf = config["timeframes"][timeframe]
    bars = int(tf.get("download_bars", 0))
    if bars <= 0:
        return int(config["freqtrade"].get("download_days", 120))
    minutes = pd.Timedelta(tf["freq"]) / pd.Timedelta(minutes=1)
    return int(math.ceil(bars * minutes / 1440)) + 1


def _run_download(config, timeframe, logger):
    settings = config["freqtrade"]
    command = settings.get("command", "freqtrade")
    command = shlex.split(command) if isinstance(command, str) else list(command)
    if len(command) == 1 and shutil.which(command[0]) is None:
        raise FileNotFoundError(
            f"找不到 freqtrade 命令 {command[0]!r}。请将其加入 PATH，或在 "
            "config.json 的 freqtrade.command 中配置绝对路径/启动命令。"
        )

    data_dir = Path(settings["data_dir"]).resolve()
    workdir = Path(settings.get("workdir", "."))
    days = download_days(config, timeframe)
    bars = int(config["timeframes"][timeframe].get("download_bars", 0))
    if bars > 0:
        logger.info("%s 需要约 %d 根K线，换算为 %d 天", timeframe, bars, days)
    # freqtrade 默认只从本地最后一根往后追加；历史不足时必须显式 --prepend
    existing = 0
    path = feather_path(config, timeframe)
    if path.exists():
        existing = len(pd.read_feather(path, columns=["date"]))
    erase = bool(settings.get("download_erase", False))
    cmd = command + [
        "download-data",
        "--exchange",
        settings.get("exchange", "binance"),
        "--trading-mode",
        settings.get("trading_mode", "futures"),
        "--pairs",
        config["pair"],
        "--timeframes",
        timeframe,
        "--days",
        str(days),
        "--datadir",
        str(data_dir.parent),
        "--config",
        settings["config"],
        "--userdir",
        settings["userdir"],
    ]
    if erase:
        logger.info("download_erase=true，清空本地数据后重新下载")
        cmd.append("--erase")
    elif bars > 0 and existing < bars:
        logger.info(
            "本地仅 %d 根，少于目标 %d 根，追加 --prepend 补齐历史", existing, bars
        )
        cmd.append("--prepend")
    logger.info("K线缺失或不是最新，执行: %s", " ".join(cmd))
    result = subprocess.run(
        cmd,
        cwd=str(workdir) if workdir.exists() else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.stdout:
        logger.info("freqtrade stdout:\n%s", result.stdout[-6000:])
    if result.returncode != 0:
        logger.error("freqtrade stderr:\n%s", result.stderr[-6000:])
        raise RuntimeError(f"freqtrade download-data 失败，退出码 {result.returncode}")


def clean_bars(frame, config, timeframe, now=None):
    """Freqtrade 的 date 是 UTC 开盘时间；只保留已经收盘的 K 线。"""
    tf = config["timeframes"][timeframe]
    features = config["features"]
    channels = list(features["channels"])
    time_column = "date" if "date" in frame.columns else "ds"
    required = [time_column, *channels]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{timeframe} feather 缺少列: {sorted(missing)}")

    now = now or pd.Timestamp.now(tz="UTC")
    frame = frame[required].copy()
    frame["ds"] = pd.to_datetime(frame[time_column], utc=True)
    for channel in channels:
        frame[channel] = pd.to_numeric(frame[channel], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    frame = frame.sort_values("ds").drop_duplicates("ds", keep="last")
    frame = frame[frame["ds"] + pd.Timedelta(tf["freq"]) <= now]
    frame = frame.dropna(subset=channels)
    if frame.empty:
        raise ValueError(f"{timeframe} 清洗后没有完整 K 线")

    # 小缺口可插值，大缺口直接拒绝，避免凭空制造大段行情。
    full_index = pd.date_range(
        start=frame["ds"].iloc[0], end=frame["ds"].iloc[-1], freq=tf["freq"]
    )
    missing_positions = np.flatnonzero(~full_index.isin(pd.DatetimeIndex(frame["ds"])))
    if missing_positions.size:
        groups = np.split(
            missing_positions, np.flatnonzero(np.diff(missing_positions) > 1) + 1
        )
        largest_gap = max(len(group) for group in groups)
        if largest_gap > features.get("max_fill_bars", 3):
            raise ValueError(
                f"{timeframe} 存在 {largest_gap} 根连续缺失 K 线，超过 max_fill_bars；"
                "请先补全数据"
            )

    frame = frame.set_index("ds").reindex(full_index)
    for channel, settings in features["channels"].items():
        if settings.get("fill") == "zero":
            frame[channel] = frame[channel].fillna(0.0)
        else:
            frame[channel] = frame[channel].interpolate(
                method="time", limit_area="inside"
            )
    if frame[channels].isna().any().any():
        raise ValueError(f"{timeframe} 特征列在填充后仍包含 NaN")
    return frame.reset_index().rename(columns={"index": "ds"})[["ds", *channels]]


def load_bars(config, timeframe, logger):
    '''
    加载 K 线数据，确保数据最新且历史长度满足 download_bars。
    '''

    path = feather_path(config, timeframe)
    settings = config["freqtrade"]
    now = pd.Timestamp.now(tz="UTC")
    expected = _expected_last_open(now, config["timeframes"][timeframe]["freq"])
    target = int(config["timeframes"][timeframe].get("download_bars", 0))

    # 最多下载两次：第一次可能只补历史（--prepend），第二次再补最新尾部
    for attempt in range(3):
        bars = None
        fresh = False
        enough = True
        if path.exists():
            bars = clean_bars(pd.read_feather(path), config, timeframe, now=now)
            fresh = bars["ds"].iloc[-1] >= expected
            enough = target <= 0 or len(bars) >= target
            if fresh and enough:
                logger.info(
                    "读取 %s: %d 根，最后收盘K线开盘时间 %s",
                    path,
                    len(bars),
                    bars["ds"].iloc[-1],
                )
                return bars
            if not fresh:
                logger.warning(
                    "%s 最后一根为 %s，预期至少为 %s",
                    timeframe,
                    bars["ds"].iloc[-1],
                    expected,
                )
            if not enough:
                logger.warning(
                    "%s 历史仅 %d 根，少于 download_bars=%d，需要补齐历史",
                    timeframe,
                    len(bars),
                    target,
                )
        else:
            logger.warning("K线文件不存在: %s", path)

        if not settings.get("download_if_stale", True):
            if bars is None:
                raise FileNotFoundError(path)
            logger.warning("已禁用自动下载，使用现有但可能不是最新的数据")
            return bars
        if attempt < 2:
            _run_download(config, timeframe, logger)
        else:
            if bars is None:
                raise RuntimeError(f"download-data 后仍无法读取 {timeframe} 数据")
            if not fresh:
                raise RuntimeError(
                    f"download-data 后 {timeframe} 数据仍不是最新，请检查交易对、时区和网络"
                )
            logger.warning(
                "%s 历史仍只有 %d 根（目标 %d 根），继续使用现有数据",
                timeframe,
                len(bars),
                target,
            )
            return bars
    raise AssertionError("unreachable")


def fracdiff_weights(d, window):
    '''
    计算 fracdiff 权重

    "fracdiff": { "d": 0.5, "window": 128 },

    :param d: fracdiff 指数
    :param window: fracdiff 窗口大小
    :return: fracdiff 权重数组
    '''
    if window < 1:
        raise ValueError("fracdiff window 必须 >= 1")
    weights = np.empty(window, dtype=np.float64)
    weights[0] = 1.0
    for k in range(1, window):
        weights[k] = -weights[k - 1] * (d - k + 1) / k
    return weights


def fracdiff_transform(values, weights):
    values = np.asarray(values, dtype=np.float64)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    if len(values) >= len(weights):
        result[len(weights) - 1 :] = np.convolve(values, weights, mode="valid")
    return result


def _transform_values(values, transform):
    values = np.asarray(values, dtype=np.float64)
    if transform == "log":
        if (values <= 0).any():
            raise ValueError("log 通道包含非正数")
        return np.log(values)
    if transform == "log1p":
        if (values <= -1).any():
            raise ValueError("log1p 通道包含 <= -1 的值")
        return np.log1p(values)
    if transform == "identity":
        return values
    raise ValueError(f"未知通道变换: {transform}")


def make_feature_frame(bars, config, timeframe):
    '''
    从 K 线数据创建特征帧，用于模型训练。
    '''
    del timeframe  # 通道规则全局一致，周期只影响窗口配置
    features = config["features"]
    fd = features["fracdiff"]  #"fracdiff": { "d": 0.5, "window": 128 },
    weights = fracdiff_weights(float(fd["d"]), int(fd["window"]))
    if len(bars) < len(weights):
        raise ValueError(f"需要至少 {len(weights)} 根原始K线用于 fracdiff 预热")

    ds = bars["ds"].iloc[len(weights) - 1 :].reset_index(drop=True)
    frames = []
    for channel, settings in features["channels"].items():
        transformed = _transform_values(bars[channel].to_numpy(), settings["transform"])
        stationary = fracdiff_transform(transformed, weights)[len(weights) - 1 :]
        if not np.isfinite(stationary).all():
            raise ValueError(f"通道 {channel} fracdiff 后包含 NaN/inf")
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": channel_id(config, channel),
                    "ds": ds,
                    "y": stationary,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def inverse_fracdiff(predictions, transformed_history, weights):
    """利用 w0=1 逐项重建原始水平值，未来值只依赖历史和已重建预测。"""
    history = np.asarray(transformed_history, dtype=np.float64)
    if len(history) < len(weights) - 1:
        raise ValueError("fracdiff 逆变换的历史长度不足")
    reconstructed = history.tolist()
    for prediction in np.asarray(predictions, dtype=np.float64):
        value = float(prediction)
        for k in range(1, len(weights)):
            value -= weights[k] * reconstructed[-k]
        reconstructed.append(value)
    return np.asarray(reconstructed[-len(predictions) :], dtype=np.float64)


def inverse_target(predictions, raw_history, config):
    '''
    逆变换目标变量，恢复原始水平值
    
    :param predictions: 预测值
    :param raw_history: 历始历史数据
    :param config: 配置字典
    :return: 原始水平值和恢复后的水平值
    '''
    target = config["features"]["target"]
    settings = config["features"]["channels"][target]
    fd = config["features"]["fracdiff"]
    
    weights = fracdiff_weights(float(fd["d"]), int(fd["window"]))
    history = _transform_values(raw_history, settings["transform"])
    level = inverse_fracdiff(predictions, history, weights)
    if settings["transform"] == "log":
        restored = np.exp(level)
    elif settings["transform"] == "log1p":
        restored = np.expm1(level)
    else:
        restored = level
    return level, restored


def architecture_metadata(config, timeframe):
    '''
    获取模型架构元数据
    
    :param config: 配置字典
    :param timeframe: 时间周期
    :return: 模型架构元数据字典
    '''
    return {
        "pair": config["pair"],
        "timeframe": timeframe,
        "freq": config["timeframes"][timeframe]["freq"],
        "horizon": config["timeframes"][timeframe]["horizon"],
        "input_size": config["timeframes"][timeframe]["input_size"],
        "down_sampling_window": config["timeframes"][timeframe]["down_sampling_window"],
        "down_sampling_layers": config["timeframes"][timeframe]["down_sampling_layers"],
        "features": config["features"],
        "model": config["model"],
    }


def version_dir(config, timeframe, version):
    return output_paths(config)["checkpoint_dir"] / timeframe / version


def find_latest_checkpoint(config, timeframe, not_after=None):
    '''
    查找最新模型checkpoint
    
    :param config: 配置字典
    :param timeframe: 时间周期
    :param not_after: 最晚日期，用于筛选
    :return: 最新模型目录
    '''

    #定位`checkpoint/{timeframe}/` ，目录不存在返回`None` 。
    root = output_paths(config)["checkpoint_dir"] / timeframe
    if not root.exists():
        return None

    #`not_after` 缺省为`date.today()`，就是取今天以及今天以前的模型
    not_after = not_after or utc_today()
    candidates = []
    for directory in root.iterdir():
        #遍历子目录，要求同时存在`metadata.json` 和`model/configuration.json` ，缺任一则跳过——这是在过滤训练中断留下的半成品目录。
        metadata_path = directory / "metadata.json"
        model_path = directory / "model" / "configuration.json"
        if not directory.is_dir() or not metadata_path.exists() or not model_path.exists():
            continue

        try:
            version_date = date.fromisoformat(directory.name)
        except ValueError:
            continue

        #保留`version_date <= not_after` 的候选。
        if version_date <= not_after:
            candidates.append((version_date, directory))

    if not candidates:
        return None
    #取日期最大的目录
    return max(candidates, key=lambda item: item[0])[1]


def read_metadata(directory):
    with (Path(directory) / "metadata.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def lightning_kwargs(config, timeframe, version):
    paths = output_paths(config)
    log_dir = paths["logs_dir"] / timeframe / version
    log_dir.mkdir(parents=True, exist_ok=True)
    return {
        "logger": CSVLogger(
            save_dir=str(paths["logs_dir"]), name=timeframe, version=version
        ),
        "default_root_dir": str(log_dir),
        "enable_checkpointing": True,
        "accelerator": config["model"].get("accelerator", "auto"),
        "devices": config["model"].get("devices", 1),
    }


def split_sizes(features, config, timeframe):
    """按配置比例切分每条序列，验证/测试从序列末尾向前取。"""
    del timeframe
    ratio = config["training"]["split_ratio"]
    counts = features.groupby("unique_id").size()
    total = int(counts.min())
    val_size = int(round(total * float(ratio["val"])))
    test_size = int(round(total * float(ratio["test"])))
    return {
        "total": total,
        "train": total - val_size - test_size,
        "val": val_size,
        "test": test_size,
    }


def split_report(features, config, timeframe):
    """生成训练/验证/测试集的划分报告，用于日志与 metadata。"""
    split = split_sizes(features, config, timeframe)
    first_id = features["unique_id"].iloc[0]
    ds = (
        features.loc[features["unique_id"] == first_id, "ds"]
        .sort_values()
        .reset_index(drop=True)
    )
    train_end = split["train"]
    val_end = train_end + split["val"]
    parts = {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, split["total"]),
    }
    report = {}
    for name, (start, end) in parts.items():
        rows = max(end - start, 0)
        report[name] = {
            "rows": rows,
            "ratio": round(rows / split["total"] * 100, 2) if split["total"] else 0.0,
            "start": ds.iloc[start].isoformat() if rows else None,
            "end": ds.iloc[end - 1].isoformat() if rows else None,
        }
    report["total"] = split["total"]
    return report


def training_schedule(features, config, timeframe, val_size, test_size, max_steps):
    """计算训练窗口数与步数换算。

    NeuralForecast 用 max_steps 控制训练总步数，没有 epochs 参数。
    每个优化步消费 windows_batch_size 个窗口，因此遍历全部窗口一次需要的步数为
    steps_per_epoch = ceil(总窗口数 / windows_batch_size)。
    训练长度会先截掉验证段与测试段，再在尾部 pad 一个 horizon；默认
    training_data_availability_threshold=0.0，目标段全为 padding 的最后一个窗口会被丢弃，
    所以每序列窗口数 = 训练长度 - input_size。
    """
    tf = config["timeframes"][timeframe]
    windows_batch_size = int(
        tf.get("windows_batch_size", config["model"].get("windows_batch_size", 1024))
    )
    if windows_batch_size <= 0:
        windows_batch_size = 1
    step_size = int(config["model"].get("step_size", 1))
    counts = features.groupby("unique_id").size()
    train_len = int(counts.min()) - int(val_size) - int(test_size)
    input_size = int(tf["input_size"])
    if train_len < input_size:
        raise ValueError(
            f"{timeframe} 训练长度 {train_len} 小于 input_size {input_size}"
        )
    raw_windows = (train_len - input_size) // step_size + 1
    per_series = max(raw_windows - 1, 1)
    total = per_series * int(len(counts))
    steps_per_epoch = math.ceil(total / windows_batch_size)
    return {
        "train_len": train_len,
        "windows_per_series": per_series,
        "windows_total": total,
        "windows_batch_size": windows_batch_size,
        "steps_per_epoch": steps_per_epoch,
        "max_steps": int(max_steps),
        "epochs": max_steps / steps_per_epoch,
    }


def down_sampling_methods(config):
    """按通道顺序生成降采样聚合方式，顺序与模型内部通道一致（unique_id 升序）。"""
    fallback = config["model"].get("down_sampling_method", "avg")
    settings_by_id = {
        channel_id(config, name): settings
        for name, settings in config["features"]["channels"].items()
    }
    return [
        settings_by_id[uid].get("down_sampling", fallback)
        for uid in sorted(channel_ids(config))
    ]


def build_model_TimeMixer(config, timeframe, version, max_steps):
    '''
    构建TimeMixer模型
    
    :param config: 配置字典
    :param timeframe: 时间周期
    :param version: 模型版本
    :param max_steps: 最大训练步数
    :return: TimeMixer模型实例
    '''
    tf = config["timeframes"][timeframe]
    model_settings = dict(config["model"])
    direction_weight = float(model_settings.pop("direction_loss_weight"))
    sharpness = float(model_settings.pop("direction_sharpness"))
    model_settings.pop("accelerator", None)
    model_settings.pop("devices", None)
    model_settings.pop("down_sampling_method", None)
    # 每步窗口数与推理窗口数按周期取，batch_size 仍由 model 统一控制
    for key in ("windows_batch_size", "inference_windows_batch_size"):
        if key in tf:
            model_settings[key] = int(tf[key])
    ids = sorted(channel_ids(config))
    close_index = ids.index(channel_id(config, config["features"]["target"]))
    loss = MSEDirectionLoss(
        direction_weight=direction_weight,
        direction_sharpness=sharpness,
        close_index=close_index,
    )
    return TimeMixer(
        h=int(tf["horizon"]),
        input_size=int(tf["input_size"]),
        n_series=len(channel_ids(config)),
        down_sampling_window=int(tf["down_sampling_window"]),
        down_sampling_layers=int(tf["down_sampling_layers"]),
        down_sampling_method=down_sampling_methods(config),
        loss=loss,
        max_steps=int(max_steps),
        alias=f"TimeMixer_{timeframe}",
        **model_settings,
        **lightning_kwargs(config, timeframe, version),
    )


def configure_daily_model(nf, config, timeframe, version):
    training = config["training"]
    model = nf.models[0]
    updates = {
        "max_steps": int(training["daily_max_steps"]),
        "learning_rate": float(training["daily_learning_rate"]),
        "val_check_steps": min(
            int(config["model"]["val_check_steps"]),
            int(training["daily_max_steps"]),
        ),
    }
    for key, value in updates.items():
        setattr(model, key, value)
        model.hparams[key] = value
    model.trainer_kwargs.update(lightning_kwargs(config, timeframe, version))
    model.trainer_kwargs["max_steps"] = updates["max_steps"]
    return nf


def save_checkpoint(
    nf, features, config, timeframe, version, mode, parent_version, extra=None
):
    directory = version_dir(config, timeframe, version)
    directory.mkdir(parents=True, exist_ok=True)
    features.to_parquet(directory / "features.parquet", index=False)
    nf.save(str(directory / "model"), overwrite=True)
    metadata = {
        "version": version,
        "mode": mode,
        "parent_version": parent_version,
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "alias": repr(nf.models[0]),
        "rows_per_channel": int(features.groupby("unique_id").size().min()),
        "data_start": features["ds"].min().isoformat(),
        "data_end": features["ds"].max().isoformat(),
        "architecture": architecture_metadata(config, timeframe),
        **(extra or {}),
    }
    with (directory / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    return directory


def update_metadata(directory, updates):
    path = Path(directory) / "metadata.json"
    with path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    metadata.update(updates)
    with path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


@register_loss
class MSEDirectionLoss(BasePointLoss):
    """MSE 作用于所有通道，方向 BCE 只作用于 close。"""

    def __init__(self, direction_weight=0.1, direction_sharpness=3.0, close_index=0):
        super().__init__(outputsize_multiplier=1, output_names=[""])
        self.direction_weight = float(direction_weight)
        self.direction_sharpness = float(direction_sharpness)
        self.close_index = int(close_index)

    @staticmethod
    def _masked_mean(values, weights):
        values = torch.where(weights != 0, values, torch.zeros_like(values))
        return torch.sum(values * weights) / torch.sum(weights).clamp_min(1e-8)

    def __call__(self, y, y_hat, y_insample=None, mask=None):
        weights = self._compute_weights(y=y, mask=mask)
        mse = self._masked_mean((y - y_hat) ** 2, weights)
        if self.direction_weight == 0:
            return mse
        if y_insample is None:
            raise ValueError("方向损失需要 y_insample")

        index = self.close_index
        close_y = y[..., index]
        close_hat = y_hat[..., index]
        previous = torch.cat((y_insample[:, -1:, index], close_y[:, :-1]), dim=1)
        true_delta = close_y - previous
        pred_delta = close_hat - previous
        close_weights = weights[..., index]
        direction_weights = close_weights * (true_delta.abs() > 1e-8)
        scale = torch.sqrt(
            self._masked_mean(true_delta.square(), direction_weights)
        ).detach().clamp_min(1e-6)
        labels = (true_delta > 0).to(close_y.dtype)
        logits = pred_delta / scale * self.direction_sharpness
        direction = F.binary_cross_entropy_with_logits(
            logits, labels, reduction="none"
        )
        return mse + self.direction_weight * self._masked_mean(
            direction, direction_weights
        )
