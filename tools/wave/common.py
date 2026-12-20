"""配置加载、路径解析、时间范围解析等通用工具（独立于 zigzag 模块）。"""

import json
import logging
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger("wave.common")

# 与 zigzag 完全一致的 16 个周期；只用于时间换算与层级排序，不做数据下载。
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

_COMMENT = re.compile(r"//[^\n]*")

# --rang 支持的时间精度：年月日 / 到小时 / 到分钟 / 到秒
STAMP_FORMATS = {8: "%Y%m%d", 10: "%Y%m%d%H", 12: "%Y%m%d%H%M", 14: "%Y%m%d%H%M%S"}

# 未指定 --rang 时默认回看的 K 线根数
DEFAULT_BARS = 100


def load_raw_json(path):
    """读取带 // 注释的 JSON（不校验结构），用于复用 zigzag 配置里的数据路径。"""
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        return json.loads(_COMMENT.sub("", handle.read()))


def load_config(config_path):
    '''
    加载配置文件，解析时间周期、时间范围等参数。
    '''

    config_path = Path(config_path).resolve()
    config = load_raw_json(config_path)
    config["_config_dir"] = config_path.parent

    for timeframe in config["timeframes"]:
        if timeframe not in TIMEFRAME_MINUTES:
            raise ValueError(f"不支持的周期 {timeframe!r}，可选：{list(TIMEFRAME_MINUTES)}")

    return config


def output_paths(config):
    '''
    解析输出路径，相对本工具配置目录解析。
    '''
    root = config["_config_dir"]
    paths = config.get("paths", {})

    def resolve(key, default):
        """解析路径，相对本工具配置目录解析。"""
        return (root / str(paths.get(key, default))).resolve()

    return {
        "database": resolve("database", "db/wave.sqlite"),
        "logs_dir": resolve("logs_dir", "logs"),
        "figure_dir": resolve("figure_dir", "figure"),
    }


def source_database(config):
    """zigzag 只读库路径（相对本工具配置目录解析）。"""
    root = config["_config_dir"]
    raw = config.get("source", {}).get("zigzag_database", "../zigzag/db/zigzag.sqlite")
    return (root / raw).resolve()


def ensure_dirs(paths):
    """db / logs / figure 三个目录按需创建。"""
    for key in ("database", "logs_dir", "figure_dir"):
        target = Path(paths[key])
        target = target.parent if key == "database" else target
        target.mkdir(parents=True, exist_ok=True)


def setup_logging(config, paths, logger, prefix):
    """日志同时写 logs/<prefix>_YYYYMMDD.log 与控制台。"""
    level = getattr(logging, str(config.get("logging", {}).get("level", "INFO")).upper(),
                    logging.INFO)
    now = pd.Timestamp.now(tz="UTC")
    log_file = Path(paths["logs_dir"]) / f"{prefix}_{now.strftime('%Y%m%d')}.log"
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.FileHandler(log_file, mode="a", encoding="utf-8"),
                    logging.StreamHandler()):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.info("日志文件: %s", log_file)


def close_logging(logger):
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)


def utc_iso(value):
    """统一的时间文本（UTC）：2026-12-17T14:20:00Z。"""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC")
    return stamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def tf_delta(timeframe):
    return pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])


def parse_stamp(text):
    """解析 20261217 / 2026121714 / 202612171420 / 20261217142022，按 UTC 解释。"""
    text = str(text).strip()
    if not text:
        return None
    fmt = STAMP_FORMATS.get(len(text))
    if fmt is None or not text.isdigit():
        raise ValueError(
            f"无法解析时间 {text!r}，支持 20261217 / 2026121714 / 202612171420 / 20261217142022")
    return pd.Timestamp(datetime.strptime(text, fmt)).tz_localize("UTC")


def parse_range(spec, timeframe):
    """解析 --rang：start-end，end 为空表示到最新。

    返回 (start, end)，end 为该时间所在 K 线收盘后的开区间上界；end 为 None 表示不设上界。
    """
    spec = str(spec or "").strip()
    if not spec:
        return None, None
    if "-" in spec:
        left, right = spec.split("-", 1)
    else:
        left, right = spec, ""
    start = parse_stamp(left)
    end = parse_stamp(right)
    if start is not None and end is not None and end < start:
        raise ValueError(f"--rang 的结束时间 {right} 早于开始时间 {left}")
    if end is not None:
        end = end + tf_delta(timeframe)
    return start, end


def default_start(timeframe, bars=DEFAULT_BARS):
    """未给 --rang 时的起点：当前周期最近 bars 根 K 线（含未收盘那根）的 open_time。"""
    span = tf_delta(timeframe)
    edge = pd.Timestamp.now(tz="UTC").floor(f"{TIMEFRAME_MINUTES[timeframe]}min")
    return edge - span * (bars - 1)


def timeframe_degree(config, timeframe):
    """周期层级：越粗 degree 越大，最小周期为 1。"""
    ordered = list(config["timeframes"])
    if timeframe not in ordered:
        raise ValueError(f"--timeframe 必须在 config.timeframes 中，可选 {ordered}")
    return ordered.index(timeframe) + 1, ordered
