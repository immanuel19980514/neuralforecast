"""K 线数据获取：与 timemixer 一致，直接复用 freqtrade 下载的 feather 数据。

- 原生周期从 freqtrade feather 读取（1m/3m/5m/15m/30m/1h/2h/4h/8h/1d/3d/1w/1M）。
- 非原生周期（2w/1Q/1Y）由更小的原生周期重采样得到。
- 历史只需保留 history_bars 根；本地不足时给 freqtrade 追加 --prepend 补齐历史。
"""

import json
import logging
import math
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("zigzag.data")

# 唯一支持的 16 个周期，顺序即层级顺序；月/季/年分钟数仅用于估算下载与重采样比例。
TIMEFRAME_MINUTES = {
    "1m": 1, "3m": 3,
    "5m": 5, "15m": 15,
    "30m": 30, "1h": 60,
    "2h": 120, "4h": 240,
    "8h": 480, "1d": 1440,
    "3d": 4320, "1w": 10080,
    "2w": 20160, "1M": 43200,
    "1Q": 129600, "1Y": 525600,
}
TIMEFRAMES = tuple(TIMEFRAME_MINUTES)

# freqtrade 可直接下载的周期；其余三个由原生周期重采样。
NATIVE = set(TIMEFRAMES) - {"2w", "1Q", "1Y"}
RESAMPLE_FROM = {"2w": "1w", "1Q": "1M", "1Y": "1M"}
RESAMPLE_RULE = {
    "1m": "1min", "3m": "3min", "5m": "5min", "15m": "15min", "30m": "30min",
    "1h": "1h", "2h": "2h", "4h": "4h", "8h": "8h", "1d": "1D", "3d": "3D",
    "1w": "W-MON", "2w": "2W-MON", "1M": "MS", "1Q": "QS", "1Y": "YS",
}

# 固定时长的周期才能做等间隔补洞
FIXED_DURATION = set(TIMEFRAMES) - {"1M", "1Q", "1Y"}

_COMMENT = re.compile(r"//[^\n]*")


def _strip_json_comments(text):
    return _COMMENT.sub("", text)


def load_config(config_path):
    config_path = Path(config_path).resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = json.loads(_strip_json_comments(f.read()))
    config["_config_dir"] = config_path.parent
    for tf in config["timeframes"]:
        if tf not in TIMEFRAME_MINUTES:
            raise ValueError(f"不支持的周期 {tf!r}，可选：{list(TIMEFRAMES)}")
    return config


def output_paths(config):
    root = config["_config_dir"]
    paths = config["paths"]

    def resolve(key, default):
        return (root / str(paths.get(key, default))).resolve()

    return {
        "database": resolve("database", "db/zigzag.sqlite"),
        "logs_dir": resolve("logs_dir", "logs"),
        "figure_dir": resolve("figure_dir", "figure"),
    }


def utc_iso(value):
    """统一的时间文本格式（UTC）：2026-12-15T08:00:00Z。

    K 线、日志、文件名、数据库字段一律使用 UTC；带其他时区的时间先转成 UTC 再格式化。
    """
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC")
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def pair_slug(config):
    return config["pair"].replace("/", "_").replace(":", "_")


def feather_path(config, timeframe):
    settings = config["freqtrade"]
    data_dir = Path(settings["data_dir"])
    mode = settings.get("trading_mode", "futures")
    return data_dir / f"{pair_slug(config)}-{timeframe}-{mode}.feather"


def history_bars(config, timeframe):
    data = config.get("data", {})
    per_tf = config["timeframes"][timeframe] or {}
    return int(per_tf.get("history_bars", data.get("history_bars", 500)))


def _download_days(config, timeframe, bars):
    minutes = TIMEFRAME_MINUTES[timeframe]
    return int(math.ceil(bars * minutes / 1440)) + 2


def _run_download(config, timeframe, bars):
    settings = config["freqtrade"]
    command = settings.get("command", "freqtrade")
    command = shlex.split(command) if isinstance(command, str) else list(command)
    if len(command) == 1 and shutil.which(command[0]) is None:
        raise FileNotFoundError(
            f"找不到 freqtrade 命令 {command[0]!r}，请在 config 的 freqtrade.command 配置绝对路径"
        )

    path = feather_path(config, timeframe)
    existing = 0
    if path.exists():
        existing = len(pd.read_feather(path, columns=["date"]))
    days = _download_days(config, timeframe, bars)
    cmd = command + [
        "download-data",
        "--exchange", settings.get("exchange", "binance"),
        "--trading-mode", settings.get("trading_mode", "futures"),
        "--pairs", config["pair"],
        "--timeframes", timeframe,
        "--days", str(days),
        "--datadir", str(Path(settings["data_dir"]).resolve().parent),
        "--config", settings["config"],
        "--userdir", settings["userdir"],
    ]
    if settings.get("download_erase", False):
        logger.info("download_erase=true，清空本地数据重新下载 %s", timeframe)
        cmd.append("--erase")
    elif existing < bars:
        logger.info("%s 本地 %d 根 < 目标 %d 根，追加 --prepend 补齐历史",
                    timeframe, existing, bars)
        cmd.append("--prepend")

    logger.info("下载 %s 数据: %s", timeframe, " ".join(cmd))
    workdir = Path(settings.get("workdir", "."))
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
        logger.info("freqtrade stdout:\n%s", result.stdout[-4000:])
    if result.returncode != 0:
        logger.error("freqtrade stderr:\n%s", result.stderr[-4000:])
        raise RuntimeError(f"freqtrade download-data 失败，退出码 {result.returncode}")


def _clean_bars(raw, config, timeframe, now):
    """统一列名、剔除未收盘 K 线、小缺口插值、大缺口报错。"""
    tf_minutes = TIMEFRAME_MINUTES[timeframe]
    max_fill = int(config.get("data", {}).get("max_fill_bars", 5))
    df = raw.rename(columns={c: str(c).lower() for c in raw.columns})
    date_col = "date" if "date" in df.columns else "open_time"
    if date_col not in df.columns:
        raise ValueError(f"{timeframe} 数据缺少 date 列，现有列: {list(raw.columns)}")
    df = df.rename(columns={date_col: "open_time"})
    for col in ("open", "high", "low", "close", "volume"):
        if col not in df.columns:
            raise ValueError(f"{timeframe} 数据缺少 {col} 列")
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], utc=True)
    df = df[["open_time", "open", "high", "low", "close", "volume"]]
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df.sort_values("open_time").drop_duplicates("open_time", keep="last")

    # 只保留已收盘 K 线
    duration = pd.Timedelta(minutes=tf_minutes)
    df = df[df["open_time"] + duration <= now]
    if df.empty:
        raise ValueError(f"{timeframe} 清洗后没有可用的已收盘 K 线")

    if timeframe in FIXED_DURATION:
        full = pd.date_range(start=df["open_time"].iloc[0], end=df["open_time"].iloc[-1],
                             freq=duration)
        missing = np.flatnonzero(~full.isin(pd.DatetimeIndex(df["open_time"])))
        if missing.size:
            groups = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
            largest = max(len(g) for g in groups)
            if largest > max_fill:
                raise ValueError(
                    f"{timeframe} 存在 {largest} 根连续缺失 K 线，超过 max_fill_bars={max_fill}；"
                    "可在 config 里把 freqtrade.download_erase 设为 true 后重跑"
                )
        df = (df.set_index("open_time")
                .reindex(full)
                .ffill(limit=max_fill)
                .dropna(subset=["close"])
                .reset_index()
                .rename(columns={"index": "open_time"}))
        df["volume"] = df["volume"].fillna(0.0)
    return df.reset_index(drop=True)


def _resample(df, timeframe):
    rule = RESAMPLE_RULE[timeframe]
    out = (df.set_index("open_time")
             .resample(rule, label="left", closed="left")
             .agg({"open": "first", "high": "max", "low": "min",
                   "close": "last", "volume": "sum"})
             .dropna(subset=["close"])
             .reset_index())
    return out


def _load_native(config, timeframe, need_bars, _depth=0):
    '''
    加载原生周期的 OHLCV 数据，返回最新 history_bars 根。
    '''
    settings = config["freqtrade"]
    path = feather_path(config, timeframe)
    now = pd.Timestamp.now(tz="UTC")
    tf_minutes = TIMEFRAME_MINUTES[timeframe]
    expected = now.floor(pd.Timedelta(minutes=tf_minutes)) - pd.Timedelta(minutes=tf_minutes)

    for attempt in range(3):
        bars = None
        if path.exists():
            bars = _clean_bars(pd.read_feather(path), config, timeframe, now)
            fresh = bool(len(bars)) and bars["open_time"].iloc[-1] >= expected
            if fresh and len(bars) >= need_bars:
                logger.info("读取 %s: %d 根（最后开盘 %s）",
                            timeframe, len(bars), bars["open_time"].iloc[-1])
                return bars
            if not fresh:
                logger.warning("%s 最后一根为 %s，预期 %s",
                               timeframe, bars["open_time"].iloc[-1], expected)
            elif len(bars) < need_bars:
                logger.warning("%s 仅 %d 根，少于所需 %d 根",
                               timeframe, len(bars), need_bars)
        else:
            logger.warning("%s 数据文件不存在: %s", timeframe, path)

        stale_ok = bool(settings.get("download_if_stale", True))
        if not stale_ok:
            if bars is None:
                raise FileNotFoundError(f"{path} 不存在且已禁用自动下载")
            logger.warning("已禁用自动下载，使用现有 %s 数据（可能不足）", timeframe)
            return bars
        if attempt >= 2:
            if bars is None:
                raise RuntimeError(f"下载后仍无法读取 {timeframe} 数据")
            logger.warning("%s 仍不足 %d 根，继续使用 %d 根", timeframe, need_bars, len(bars))
            return bars
        _run_download(config, timeframe, need_bars)

    raise AssertionError("unreachable")


def load_bars(config, timeframe):
    """加载单个周期的 OHLCV，返回最新 history_bars 根。"""
    target = history_bars(config, timeframe)
    if timeframe in NATIVE:
        bars = _load_native(config, timeframe, target)
    else:
        source = RESAMPLE_FROM[timeframe]
        ratio = math.ceil(TIMEFRAME_MINUTES[timeframe] / TIMEFRAME_MINUTES[source])
        need = int(target * ratio * 1.05) + 10
        if need > 200000:
            raise ValueError(
                f"{timeframe} 需从 {source} 重采样约 {need} 根原始 K 线，数据量过大；"
                "请改用更接近的原生周期，或直接使用原生周期"
            )
        logger.info("%s 由 %s 重采样，需要 %d 根源数据", timeframe, source, need)

        # 重采样前先加载原始数据，避免重复下载
        raw = load_bars(config, source)
        bars = _resample(raw, timeframe)
    bars = bars.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)

    if len(bars) > target:
        bars = bars.tail(target).reset_index(drop=True)
    logger.info("%s 就绪: %d 根，%s ~ %s", timeframe, len(bars),  bars["open_time"].iloc[0], bars["open_time"].iloc[-1])
    return bars
