"""绘制单周期 ZigZag 枢轴图，以及使用最低周期 K 线的多周期枢轴嵌套图。"""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import TIMEFRAME_MINUTES, output_paths, utc_iso

logger = logging.getLogger("zigzag.chart")

# Windows 常见中文字体，避免中文标签显示为方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 与 data.TIMEFRAMES 完全一致的 16 级配色；浅色为同组较细周期。
TIMEFRAME_COLORS = {
    "1m": "#FFCC80", "3m": "#FF9800",       # 淡橙 / 橙
    "5m": "#FFF176", "15m": "#FDD835",      # 淡黄 / 黄
    "30m": "#81C784", "1h": "#43A047",      # 淡绿 / 绿
    "2h": "#EF9A9A", "4h": "#E53935",       # 淡红 / 红
    "8h": "#CE93D8", "1d": "#8E24AA",       # 淡紫 / 紫
    "3d": "#90CAF9", "1w": "#1E88E5",       # 淡蓝 / 蓝
    "2w": "#80DEEA", "1M": "#00ACC1",       # 淡青 / 青
    "1Q": "#9E9E9E", "1Y": "#000000",       # 淡黑（灰）/ 黑
}

# 画布配色：由 config.draw.background 选择，默认 black。
BACKGROUNDS = {
    "black": {"figure": "#0d0d0d", "axes": "#111111", "text": "#e6e6e6",
              "grid": "#5a5a5a", "up": "#26a69a", "down": "#ef5350"},
    "white": {"figure": "#ffffff", "axes": "#ffffff", "text": "#222222",
              "grid": "#cccccc", "up": "#26a69a", "down": "#ef5350"},
}


def _palette(config):
    """取背景配色；非法取值直接报错，避免悄悄回落到默认。"""
    name = str(config.get("draw", {}).get("background", "black")).lower()
    if name not in BACKGROUNDS:
        raise ValueError(f"draw.background 只支持 {sorted(BACKGROUNDS)}，收到 {name!r}")
    return BACKGROUNDS[name]


def _visible(color, palette):
    """深色背景下把纯黑等过暗的颜色提亮，避免折线与背景混在一起。"""
    if palette is not BACKGROUNDS["black"]:
        return color
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#dddddd" if 0.299 * red + 0.587 * green + 0.114 * blue < 40 else color


def _points(conn, timeframe, since, until):
    return conn.execute(
        """SELECT pivot_time, price, kind, is_confirmed, probability FROM pivot
           WHERE timeframe = ? AND pivot_time >= ? AND pivot_time <= ?
           ORDER BY pivot_time""",
        (timeframe, since, until),
    ).fetchall()


def _naive_utc(value):
    """转成不带时区的 UTC 时间，供 matplotlib 时间轴直接使用。"""
    return pd.Timestamp(value).tz_convert("UTC").tz_localize(None)


def _snap_index(times, frame, stamp, span, kind):
    """把上级枢轴时间映射到最低周期里真正产生该极值的那根 K 线。

    上级枢轴的时间是其 K 线开盘时间，而极值由内部某根更细的 K 线产生
    （例如 30m 06:30 的最低点出现在 5m 06:50）。合并图以最低周期 K 线为横轴时，
    若直接画在开盘时间上，同一枢轴在不同级别会落在不同位置；这里在上级 K 线覆盖的
    范围内按 kind 取同向极值所在的那根子 K 线（同价取最新），使各级别落点重合。
    """
    values = times.to_numpy()
    start = int(np.searchsorted(values, stamp.to_datetime64(), side="left"))
    if start >= len(values):
        return len(values) - 1
    end = int(np.searchsorted(values, (stamp + span).to_datetime64(), side="left"))
    window = frame.iloc[start:end]
    if window.empty:
        return start
    series = window["low" if kind == "low" else "high"].to_numpy(dtype=float)
    finder = np.argmin if kind == "low" else np.argmax
    return start + len(series) - 1 - int(finder(series[::-1]))


def _time_ticks(span):
    """按跨度选择自然时间刻度：整刻钟 / 整小时 / 整日。"""
    if span <= pd.Timedelta(hours=6):
        return mdates.MinuteLocator(byminute=range(0, 60, 15)), "%H:%M"
    if span <= pd.Timedelta(days=2):
        return mdates.HourLocator(byhour=range(0, 24, 3)), "%m-%d %H:%M"
    interval = 1 if span <= pd.Timedelta(days=12) else max(1, span.days // 8)
    return mdates.DayLocator(interval=interval), "%m-%d"


def _draw_candles(axes, frame, times, palette):
    for index, row in enumerate(frame.itertuples(index=False)):
        color = palette["up"] if row.close >= row.open else palette["down"]
        x = times.iloc[index]
        axes.vlines(x, row.low, row.high, color=color, linewidth=0.7)
        axes.plot([x, x], [row.open, row.close], color=color, linewidth=2.4)


def _draw_pivots(axes, conn, timeframe, frame, times, linewidth=1.4, markersize=3,
                 annotate_pending=True, base_times=None, palette=BACKGROUNDS["white"]):
    """按该周期固定颜色绘制枢轴折线，候选枢轴用同色 x 标记。

    base_times 不为空时（合并图里的非最低周期），把枢轴横坐标对齐到最低周期中
    真正产生该极值的那根 K 线，保证同一枢轴在不同级别显示在同一位置。
    """
    since = utc_iso(frame["open_time"].iloc[0])
    until = utc_iso(frame["open_time"].iloc[-1])
    color = _visible(TIMEFRAME_COLORS[timeframe], palette)
    span = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    xs, ys = [], []
    pending = []
    for pivot in _points(conn, timeframe, since, until):
        stamp = _naive_utc(pivot["pivot_time"])
        if base_times is not None:
            stamp = times.iloc[_snap_index(base_times, frame, stamp, span, pivot["kind"])]
        xs.append(stamp)
        ys.append(pivot["price"])
        if not pivot["is_confirmed"]:
            pending.append((stamp, pivot))
    if xs:
        axes.plot(xs, ys, color=color, linewidth=linewidth, marker="o",
                  markersize=markersize, label=f"{timeframe}（{len(xs)} 枢轴）", zorder=4)
    for stamp, pivot in pending:
        axes.scatter(stamp, pivot["price"], marker="x", s=60, color=color, zorder=6)
        if annotate_pending:
            axes.annotate(f"未确认 {pivot['probability']:.2f}", (stamp, pivot["price"]),
                          textcoords="offset points", xytext=(6, 8), fontsize=8, color=color)
    return len(xs)


def _format_time_axis(axes, times, palette):
    locator, fmt = _time_ticks(times.iloc[-1] - times.iloc[0])
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    axes.tick_params(axis="x", labelsize=8, colors=palette["text"])
    axes.tick_params(axis="y", colors=palette["text"])
    for label in axes.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")


def _visible_frame(source, limit):
    frame = source.tail(limit).reset_index(drop=True)
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    times = frame["open_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    return frame, times


def _save(figure, axes, times, figure_dir, filename, title, palette):
    figure.patch.set_facecolor(palette["figure"])
    axes.set_facecolor(palette["axes"])
    axes.set_title(title, color=palette["text"])
    axes.set_xlabel("时间（UTC）", color=palette["text"])
    axes.set_ylabel("price", color=palette["text"])
    axes.grid(alpha=0.25, color=palette["grid"])
    for spine in axes.spines.values():
        spine.set_color(palette["grid"])
    handles, labels = axes.get_legend_handles_labels()
    if handles:
        axes.legend(loc="upper left", facecolor=palette["axes"],
                    edgecolor=palette["grid"], labelcolor=palette["text"])
    _format_time_axis(axes, times, palette)
    figure.tight_layout()
    path = figure_dir / filename
    figure.savefig(path, dpi=120, facecolor=palette["figure"])
    plt.close(figure)
    logger.info("ZigZag 图已写入 %s", path)
    return str(path)


def _render_single(conn, config, timeframe, source, limit, figure_dir, run_stamp):
    palette = _palette(config)
    frame, times = _visible_frame(source, limit)
    figure, axes = plt.subplots(figsize=(16, 7))
    _draw_candles(axes, frame, times, palette)
    point_count = _draw_pivots(axes, conn, timeframe, frame, times, palette=palette)

    title = (f"{config['pair']} {timeframe} ZigZag "
             f"（枢轴 {point_count} 个，{len(frame)} 根K线）")
    return _save(figure, axes, times, figure_dir, f"{timeframe}_zigzag_{run_stamp}.png",
                 title, palette)


def _render_combined(conn, config, timeframes, bars, limit, figure_dir, run_stamp):
    """所有级别枢轴叠加到最低周期 K 线，直观展示父子层级嵌套。"""
    palette = _palette(config)
    base = min(timeframes, key=lambda tf: TIMEFRAME_MINUTES[tf])
    source = bars.get(base)
    if source is None or source.empty:
        return None
    frame, times = _visible_frame(source, limit)
    figure, axes = plt.subplots(figsize=(18, 8))
    _draw_candles(axes, frame, times, palette)

    # 细周期先画、粗周期后画，避免粗级别折线被覆盖。
    ordered = sorted(timeframes, key=lambda tf: TIMEFRAME_MINUTES[tf])
    counts = {}
    for rank, timeframe in enumerate(ordered):
        counts[timeframe] = _draw_pivots(
            axes, conn, timeframe, frame, times,
            linewidth=1.1 + rank * 0.22, markersize=2.5 + rank * 0.25,
            annotate_pending=False,
            base_times=None if timeframe == base else times,
            palette=palette,
        )
    title = (f"{config['pair']} 多周期枢轴嵌套（K线={base}；"
             + "，".join(f"{tf}:{counts[tf]}" for tf in ordered) + "）")
    return _save(figure, axes, times, figure_dir, f"combined_zigzag_{run_stamp}.png",
                 title, palette)


def render(conn, config, timeframes, bars):
    if not config.get("draw", {}).get("enabled", True):
        logger.info("draw.enabled=false，跳过绘图")
        return []
    figure_dir = output_paths(config)["figure_dir"]
    figure_dir.mkdir(parents=True, exist_ok=True)
    limit = int(config.get("draw", {}).get("bars", 300))
    run_stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M%S")
    written = []

    for timeframe in timeframes:
        source = bars.get(timeframe)
        if source is None or source.empty:
            continue
        written.append(_render_single(
            conn, config, timeframe, source, limit, figure_dir, run_stamp))
    combined = _render_combined(conn, config, timeframes, bars, limit, figure_dir, run_stamp)
    if combined is not None:
        written.append(combined)
    return written
