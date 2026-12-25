"""tools/wave/chart.py —— 把波浪画到 K 线图上。

数据来源：
- K 线：整窗来自 zigzag 配置里 freqtrade 的 feather 文件（zigzag.sqlite 的 kline 只存枢轴 K 线）；
- 波浪：读 wave.sqlite 的 wave / wave_pivot，枢轴价格与时间从 zigzag.sqlite 的 pivot 补齐。

绘图约定：
- 本周期 zigzag 枢轴用最细虚线（--params zigzag），黑底白线、白底黑线；
- 波浪线宽 = layer - 1（layer 见 wave.layer，MonoWave=1 时取最小 0.8px）；
- 每个 leg 一个矩形框，上下为 leg 的 high/low 再各加 10px，左右到枢轴 K 线外沿；
- 不同周期用 zigzag 的 TIMEFRAME_COLORS 配色，背景取 zigzag 配置的 draw.background；
- 一张图最适合的 K 线根数取 zigzag 配置的 draw.bars。
"""

import logging
import os
import webbrowser
from pathlib import Path

import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

import common
import patterns as pt

logger = logging.getLogger("wave.chart")

# Windows 常见中文字体，避免中文标签显示为方块
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 与 tools/zigzag/chart.py 完全一致的 16 级配色；浅色为同组较细周期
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

# 画布配色：由 zigzag 配置的 draw.background 选择，默认 black
BACKGROUNDS = {
    "black": {"figure": "#0d0d0d", "axes": "#111111", "text": "#e6e6e6",
              "grid": "#5a5a5a", "up": "#26a69a", "down": "#ef5350", "zigzag": "#ffffff"},
    "white": {"figure": "#ffffff", "axes": "#ffffff", "text": "#222222",
              "grid": "#cccccc", "up": "#26a69a", "down": "#ef5350", "zigzag": "#000000"},
}

# --params 的可选值；逗号分隔，可写全称，也可只写首字母
PARAMS = ("zigzag", "label", "name", "rect", "pattern", "child", "up", "delete", "open",
          "wavecompose")
# 未指定 --params 时默认打开的展示项（delete / open 是动作，不默认开启）
DEFAULT_PARAMS = ("zigzag", "label", "name", "rect", "pattern")

# 矩形框：上下各留 5px，左右到枢轴 K 线外沿（K 线实体线宽 2.4px 的一半）
RECT_PAD_PX = 5.0
CANDLE_HALF_PX = 1.2
DPI = 120
# 文字按固定行位排版（points）：普通浪第 1/2 行放本级/上级 label，第 3/5 行放 name；
# 组合浪 label 为 wave/mono 第 1 行、leg/junction 第 2 行，name 依次为第 3/4/5/6 行。
# 高点上排、低点下排，不做相对位置计算
LINE_PT = 8.0
LABEL_OFFSET_PT = LINE_PT
LABEL_UPPER_OFFSET_PT = 2 * LINE_PT
NAME_OFFSET_PT = 3 * LINE_PT
NAME_UPPER_OFFSET_PT = 5 * LINE_PT
# 子浪的标签/名字向右让开父浪的宽度
LABEL_CHAR_PT = 7.0
NAME_CHAR_PT = 30.0

# 预测图里每个候选波型一种颜色（前 N 名按权重排序）
FORECAST_COLORS = ("#ffd54f", "#4dd0e1", "#ba68c8", "#81c784",
                   "#ff8a65", "#90a4ae", "#f06292", "#aed581")


def attach_logger(parent):
    """图表日志复用 wavetools 的 handler，写进同一个日志文件。"""
    logger.setLevel(parent.level)
    logger.propagate = False
    logger.handlers = parent.handlers


def parse_params(text):
    """解析 --params：逗号分隔，可写全称或首字母（如 z,l,n,r,p,d,o）。"""
    if text is None:
        return set(DEFAULT_PARAMS)
    chosen = set()
    for token in (item.strip().lower() for item in str(text).split(",")):
        if not token:
            continue
        match = [name for name in PARAMS if name == token or name[0] == token]
        if not match:
            raise ValueError(
                f"未知的 --params 取值 {token!r}，可选：{', '.join(PARAMS)}（或各自首字母）")
        chosen.update(match)
    return chosen or set(DEFAULT_PARAMS)


# --------------------------------------------------------------------------- 数据


def _palette(config):
    """取背景配色：沿用 zigzag 配置的 draw.background；非法取值直接报错，避免悄悄回落到默认。"""
    name = str(zigzag_settings(config).get("draw", {}).get("background", "black")).lower()
    if name not in BACKGROUNDS:
        raise ValueError(f"draw.background 只支持 {sorted(BACKGROUNDS)}，收到 {name!r}")
    return BACKGROUNDS[name]


def _visible(color, palette):
    """深色背景下把纯黑等过暗的颜色提亮，避免折线与背景混在一起。"""
    if palette is not BACKGROUNDS["black"]:
        return color
    red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#dddddd" if 0.299 * red + 0.587 * green + 0.114 * blue < 40 else color


def bars_path(config, timeframe):
    """该周期的整窗 K 线文件；路径沿用 zigzag 配置的 freqtrade.data_dir。"""
    settings = zigzag_settings(config)["freqtrade"]
    slug = str(config["pair"]).replace("/", "_").replace(":", "_")
    mode = settings.get("trading_mode", "futures")
    return Path(settings["data_dir"]) / f"{slug}-{timeframe}-{mode}.feather"


def zigzag_settings(config):
    """zigzag 的配置：K 线文件路径与一张图的 K 线数量都沿用它的配置。"""
    root = config["_config_dir"]
    raw = config.get("source", {}).get("zigzag_config", "../zigzag/config.json")
    return common.load_raw_json(root / raw)


def page_bars(config):
    """一张图最适合的 K 线根数：在 zigzag 的 config.json 里配置（draw.bars）。"""
    return int(zigzag_settings(config).get("draw", {}).get("bars", 400))


def load_bars(config, timeframe, start, end):
    """读取 [start, end) 的完整 K 线；feather 缺失时明确报错。"""
    path = bars_path(config, timeframe)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {timeframe} 的 K 线文件: {path}；绘图需要完整 K 线，请先用 zigzag 工具下载数据")
    frame = pd.read_feather(path)
    frame.columns = [str(name).lower() for name in frame.columns]
    date_col = "date" if "date" in frame.columns else "open_time"
    if date_col not in frame.columns:
        raise ValueError(f"{path.name} 缺少 date 列，现有列: {list(frame.columns)}")
    frame = frame.rename(columns={date_col: "open_time"})
    frame["open_time"] = pd.to_datetime(frame["open_time"], utc=True)
    for name in ("open", "high", "low", "close"):
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    frame = frame[["open_time", "open", "high", "low", "close"]]
    frame = frame.dropna().sort_values("open_time").drop_duplicates("open_time", keep="last")
    if start is not None:
        frame = frame[frame["open_time"] >= start]
    if end is not None:
        frame = frame[frame["open_time"] < end]
    logger.info("%s 读取 K 线 %d 根（%s）", timeframe, len(frame), path.name)
    return frame.reset_index(drop=True)


def load_waves(conn, timeframe=None, ids=None, include_children=False):
    """读取波浪行；指定 ids 时按 id 取（含子浪）；默认只取顶层波浪，递归子浪按需带上。"""
    if ids:
        marks = ",".join("?" for _ in ids)
        if include_children:
            # 指定 id 时把它们的递归子浪一起取出来（--params child）
            rows = conn.execute(
                f"""WITH RECURSIVE tree(id) AS (
                        SELECT id FROM wave WHERE id IN ({marks})
                        UNION ALL
                        SELECT child.id FROM wave AS child
                        JOIN tree ON child.parent_wave_id = tree.id)
                    SELECT * FROM wave WHERE id IN (SELECT id FROM tree)
                    ORDER BY layer, start_time""", tuple(ids)).fetchall()
        else:
            rows = conn.execute(
                f"SELECT * FROM wave WHERE id IN ({marks}) ORDER BY start_time, rank",
                tuple(ids)).fetchall()
    elif timeframe:
        rows = conn.execute(
            "SELECT * FROM wave WHERE timeframe = ? AND parent_wave_id IS NULL "
            "ORDER BY start_time, rank", (timeframe,)).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM wave WHERE parent_wave_id IS NULL "
            "ORDER BY start_time, rank").fetchall()
    if include_children and timeframe:
        rows += conn.execute(
            "SELECT * FROM wave WHERE timeframe = ? AND parent_wave_id IS NOT NULL "
            "ORDER BY layer, start_time", (timeframe,)).fetchall()
    return [dict(row) for row in rows]


def load_children(conn, wave_ids):
    """递归取出这些波浪的全部子浪行（--params up 叠加 MultiWave 时需要画出各层）。"""
    if not wave_ids:
        return []
    marks = ",".join("?" for _ in wave_ids)
    rows = conn.execute(
        f"""WITH RECURSIVE tree(id) AS (
                SELECT id FROM wave WHERE id IN ({marks})
                UNION ALL
                SELECT child.id FROM wave AS child
                JOIN tree ON child.parent_wave_id = tree.id)
            SELECT * FROM wave
            WHERE id IN (SELECT id FROM tree) AND parent_wave_id IS NOT NULL
            ORDER BY layer, start_time""", tuple(wave_ids)).fetchall()
    return [dict(row) for row in rows]


def load_compose_waves(conn, timeframe):
    """读取 wave_compose 中的组合波浪，并补齐绘图用的通用字段。

    组合波浪不参与 rank 排名：rank / parent_wave_id 统一给 None，
    与 wave 表行共用绘图函数，但 id 属于 wave_compose 空间
    （wave 标成 #w{id}、junction 标成 #j{id}、leg 标成 #l{id}、mono 标成 #m{id}）。
    """
    rows = conn.execute(
        "SELECT * FROM wave_compose WHERE timeframe = ? ORDER BY start_time",
        (timeframe,)).fetchall()
    waves = []
    for row in rows:
        item = dict(row)
        item["compose"] = True
        item["rank"] = None
        item["parent_wave_id"] = None
        item["locked"] = 0
        item["layer"] = 2
        waves.append(item)
    return waves


def load_compose_legs(conn, source, compose_id):
    """组合点使用落库时的准确时间；价格、方向仍从源 pivot 补齐，旧行回退到源时间。"""
    rows = conn.execute(
        """SELECT seq, label, leg_direction, pivot_id, pivot_time FROM wave_compose_pivot
           WHERE compose_id = ? ORDER BY seq""", (compose_id,)).fetchall()
    if not rows:
        return []
    pivot_ids = [row["pivot_id"] for row in rows]
    marks = ",".join("?" for _ in pivot_ids)
    points = {row["id"]: row for row in source.execute(
        f"SELECT id, pivot_time, price, kind FROM pivot WHERE id IN ({marks})", pivot_ids)}
    legs = []
    for row in rows:
        point = points.get(row["pivot_id"])
        if point is None:
            logger.warning("组合波浪 %s 的枢轴 %s 已不存在，跳过", compose_id, row["pivot_id"])
            return []
        legs.append({
            "seq": row["seq"],
            "label": row["label"],
            "direction": row["leg_direction"] or "",
            "time": pd.Timestamp(row["pivot_time"] or point["pivot_time"]).tz_convert("UTC"),
            "price": float(point["price"]),
            "kind": point["kind"],
        })
    return legs


def load_legs(conn, source, wave_id):
    """一个波浪的枢轴序列：wave_pivot 给序号/标签/方向，价格与时间取自 zigzag 的 pivot。"""
    rows = conn.execute(
        """SELECT seq, label, leg_direction, pivot_id FROM wave_pivot
           WHERE wave_id = ? ORDER BY seq""", (wave_id,)).fetchall()
    if not rows:
        return []
    pivot_ids = [row["pivot_id"] for row in rows]
    marks = ",".join("?" for _ in pivot_ids)
    points = {row["id"]: row for row in source.execute(
        f"SELECT id, pivot_time, price, kind FROM pivot WHERE id IN ({marks})", pivot_ids)}
    legs = []
    for row in rows:
        point = points.get(row["pivot_id"])
        if point is None:
            logger.warning("波浪 %s 的枢轴 %s 已不存在，跳过", wave_id, row["pivot_id"])
            return []
        legs.append({
            "seq": row["seq"],
            "label": row["label"],
            "direction": row["leg_direction"] or "",
            "time": pd.Timestamp(point["pivot_time"]).tz_convert("UTC"),
            "price": float(point["price"]),
            "kind": point["kind"],
        })
    return legs


def load_parent(conn, source, wave):
    """子波浪所属的上级分形：id 与它落在父浪的哪条 leg 上。

    父子周期枢轴 id 不同，不能按 id 对齐；按时间找包含子浪起点的父级 leg，
    取该 leg 的标签（例如 a / b / 1 / 2）。
    """
    parent_id = wave.get("parent_wave_id")
    if not parent_id:
        return None
    row = conn.execute("SELECT id FROM wave WHERE id = ?", (parent_id,)).fetchone()
    if row is None:
        return None
    label = ""
    start = pd.Timestamp(wave["start_time"])
    legs = load_legs(conn, source, parent_id)
    for previous, leg in zip(legs, legs[1:]):
        if previous["time"] <= start < leg["time"]:
            label = leg["label"] or ""
            break
    return {"id": row["id"], "label": label}


def group_windows(waves):
    """按窗口基线把同窗口的其它波型归类。

    基线的 pattern 不再是固定的 fractal（命中真实波型时会写成 zigzag_3 等），
    所以这里改用区间包含关系定位基线：跨度最大的顶层波浪先成组，
    其余顶层波浪落在哪个基线区间里就归到那个组；完全孤立的波浪单独成组。
    """
    tops = sorted((wave for wave in waves if wave["parent_wave_id"] is None),
                  key=lambda wave: pd.Timestamp(wave["end_time"]) - pd.Timestamp(wave["start_time"]),
                  reverse=True)
    groups = []
    for wave in tops:
        for anchor, members in groups:
            if _contained(wave, anchor):
                members.append(wave)
                break
        else:
            groups.append((wave, []))
    return groups


def _contained(wave, anchor):
    """该波浪是否落在锚点（窗口基线）的起止区间内。"""
    return (wave["parent_tf"] == anchor["parent_tf"]
            and pd.Timestamp(wave["start_time"]) >= pd.Timestamp(anchor["start_time"])
            and pd.Timestamp(wave["end_time"]) <= pd.Timestamp(anchor["end_time"]))


def select_top(groups, top):
    """按库里已经算好的得分名次取每个 leg 的波浪。

    top=0 取该窗口的基线（跨度最大的那条）；top=k 取第 k 名，
    该 leg 不足 k 名时用它的最后一名。
    """
    chosen = []
    for fractal, members in groups:
        if top == 0:
            chosen.append(fractal)
            continue
        ordered = sorted([fractal] + members, key=lambda wave: wave["rank"] or 0)
        match = next((wave for wave in ordered if wave["rank"] == top), None)
        chosen.append(match or ordered[-1])
    return chosen


def _centered_bars(bars, waves, limit, timeframe):
    """让这些波浪尽量居中：窗口默认 limit 根，跨度更大时自动放宽到能放下它们。"""
    values = bars["open_time"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    first = min(_naive(wave["start_time"]) for wave in waves)
    last = max(_naive(wave["end_time"]) for wave in waves)
    left = int(np.searchsorted(values, first.to_datetime64(), side="left"))
    right = int(np.searchsorted(values, last.to_datetime64(), side="right")) - 1
    right = max(right, left)
    width = min(len(bars), max(limit, right - left + 1 + 4))
    begin = max(0, min((left + right) // 2 - width // 2, len(bars) - width))
    frame = bars.iloc[begin:begin + width].reset_index(drop=True)
    logger.info("按 --figure 居中取 %d 根 K 线（%s）", len(frame), timeframe)
    return frame


def _range_pages(bars, start, end, page):
    """按一张图最适合的 K 线数量（page）把 --range 切成若干页。

    - 范围不足一页：先向更晚的 K 线补，补到数据末尾还不够再向更早补；
    - 范围在 1.5 页以内：压成一张图，不补也不切；
    - 超过 1.5 页：按 page 根一页切分，最后一页不足一页时同样补齐。
    """
    values = bars["open_time"].dt.tz_convert("UTC").dt.tz_localize(None).to_numpy()
    left = int(np.searchsorted(values, _naive(start).to_datetime64(), side="left"))
    right = int(np.searchsorted(values, _naive(end).to_datetime64(), side="left"))
    left = min(max(left, 0), len(bars))
    right = min(max(right, left), len(bars))
    total = right - left
    if total <= 0:
        return []
    page = max(1, min(page, len(bars)))
    windows = []
    if total <= int(page * 1.5):
        width = min(len(bars), max(page, total))
        begin = max(0, min(left, len(bars) - width))
        windows.append((begin, begin + width))
    else:
        begin = left
        while begin < right:
            if right - begin <= page:
                begin = max(0, min(begin, len(bars) - page))
                windows.append((begin, min(len(bars), begin + page)))
                break
            windows.append((begin, begin + page))
            begin += page
    return [bars.iloc[first:last].reset_index(drop=True) for first, last in windows]


# --------------------------------------------------------------------------- 绘图


def _naive(value):
    """转成不带时区的 UTC 时间，供 matplotlib 时间轴直接使用。"""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _stamp(value):
    """统一成 UTC 时区的时间（预测结果里的 ISO 文本都是 UTC）。"""
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _rgba(color, alpha):
    red, green, blue = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return red, green, blue, alpha


def _time_ticks(span):
    """按跨度选择自然时间刻度：整刻钟 / 整小时 / 整日。"""
    if span <= pd.Timedelta(hours=6):
        return mdates.MinuteLocator(byminute=range(0, 60, 15)), "%H:%M"
    if span <= pd.Timedelta(days=2):
        return mdates.HourLocator(byhour=range(0, 24, 3)), "%m-%d %H:%M"
    interval = 1 if span <= pd.Timedelta(days=12) else max(1, span.days // 8)
    return mdates.DayLocator(interval=interval), "%m-%d"


def _format_time_axis(axes, times, palette):
    locator, fmt = _time_ticks(times.iloc[-1] - times.iloc[0])
    axes.xaxis.set_major_locator(locator)
    axes.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    axes.tick_params(axis="x", labelsize=8, colors=palette["text"])
    axes.tick_params(axis="y", colors=palette["text"])
    for label in axes.get_xticklabels():
        label.set_rotation(30)
        label.set_horizontalalignment("right")


def _draw_candles(axes, frame, times, palette):
    for index, row in enumerate(frame.itertuples(index=False)):
        color = palette["up"] if row.close >= row.open else palette["down"]
        stamp = times.iloc[index]
        axes.vlines(stamp, row.low, row.high, color=color, linewidth=0.7)
        axes.plot([stamp, stamp], [row.open, row.close], color=color, linewidth=2.4)


def _draw_zigzag(axes, source, timeframe, start, end, palette):
    """本周期 zigzag 枢轴：最细的虚线，黑底白色、白底黑色。"""
    rows = source.execute(
        """SELECT pivot_time, price FROM pivot
           WHERE timeframe = ? AND pivot_time >= ? AND pivot_time < ?
           ORDER BY pivot_time""",
        (timeframe, common.utc_iso(start), common.utc_iso(end))).fetchall()
    if not rows:
        return 0
    axes.plot([_naive(row["pivot_time"]) for row in rows],
              [float(row["price"]) for row in rows],
              color=palette["zigzag"], linewidth=0.5, linestyle=(0, (2, 2)), zorder=3,
              label=f"{timeframe} 枢轴")
    return len(rows)


def _wave_width(wave):
    """线宽按 layer 递增：2 层 0.5px、3 层 1px、4 层 1.5px，每深一层加 0.5px。"""
    layer = max(int(wave.get("layer") or 2), 2)
    return 0.5 * (layer - 1)


def _draw_wave_lines(axes, waves, legs_by_wave, palette, width=None, label=None):
    """波浪折线：名次靠后的先画，rank=1 最后画在最上层，所有波型一视同仁。

    width 给定时统一用它（上级周期叠加固定 2px），否则按 layer 分档；
    label 只给这一组的第一条打图例，图例里每个来源只出现一次。
    """
    ordered = sorted(waves, key=lambda wave: wave["rank"] or 0, reverse=True)
    legend = label
    for wave in ordered:
        legs = legs_by_wave.get(wave["id"]) or []
        if len(legs) < 2:
            continue
        color = _visible(TIMEFRAME_COLORS.get(wave["timeframe"], palette["text"]), palette)
        axes.plot([_naive(leg["time"]) for leg in legs], [leg["price"] for leg in legs],
                  color=color, linewidth=width if width is not None else _wave_width(wave),
                  solid_capstyle="round", zorder=5, label=legend or None)
        legend = None


def _leg_bounds(frame, times, left, right):
    """leg 左右枢轴 K 线之间的最低/最高价（含影线）。"""
    values = times.to_numpy()
    start = int(np.searchsorted(values, _naive(left).to_datetime64(), side="left"))
    stop = int(np.searchsorted(values, _naive(right).to_datetime64(), side="right"))
    window = frame.iloc[start:stop]
    if window.empty:
        return None
    return float(window["low"].min()), float(window["high"].max())


def _rect_style(config, palette):
    """矩形框配色：config.draw.rect 可覆盖上涨/下跌颜色与填充、边框透明度。"""
    raw = config.get("draw", {}).get("rect", {}) or {}
    return {
        "up": str(raw.get("up", palette["up"])),
        "down": str(raw.get("down", palette["down"])),
        "alpha": float(raw.get("alpha", 0.10)),
        "edge_alpha": float(raw.get("edge_alpha", 0.45)),
    }


def _draw_rects(axes, waves, legs_by_wave, parents, frame, times, palette, style):
    """每个 leg 一个矩形框：上下 = leg 的 high/low 各加 10px，左右到枢轴 K 线外沿。"""
    x_min, x_max = axes.get_xlim()
    y_min, y_max = axes.get_ylim()
    bbox = axes.get_window_extent()
    x_half = (x_max - x_min) * CANDLE_HALF_PX / bbox.width
    y_pad = (y_max - y_min) * RECT_PAD_PX / bbox.height

    for wave in waves:
        legs = legs_by_wave.get(wave["id"]) or []
        if len(legs) < 2:
            continue
        tops = []
        for previous, leg in zip(legs, legs[1:]):
            bounds = _leg_bounds(frame, times, previous["time"], leg["time"])
            if bounds is None:
                continue
            low, high = bounds
            direction = leg["direction"] or ("up" if leg["price"] >= previous["price"] else "down")
            color = style["up"] if direction == "up" else style["down"]
            left = mdates.date2num(_naive(previous["time"])) - x_half
            right = mdates.date2num(_naive(leg["time"])) + x_half
            bottom = low - y_pad
            top = high + y_pad
            axes.add_patch(Rectangle(
                (left, bottom), right - left, top - bottom,
                facecolor=_rgba(color, style["alpha"]),
                edgecolor=_rgba(color, style["edge_alpha"]),
                linewidth=0.6, zorder=2))
            tops.append(((left + right) / 2, top))
        # 上级 leg 的信息写在该波浪最高那个框的上边框上方（每条 leg 框重复写会盖住 K 线）
        parent = parents.get(wave["id"])
        if parent and tops:
            x_mid, y_top = max(tops, key=lambda item: item[1])
            text = f"#{parent['id']}"
            if parent["label"]:
                text += f" {parent['label']}"
            axes.annotate(text, (x_mid, y_top), textcoords="offset points",
                          xytext=(0, 2), fontsize=5.5, color=palette["text"],
                          alpha=0.7, ha="center", va="bottom", zorder=6)


def _label_depth(wave, by_id):
    """子浪标签要横向让开父浪标签：返回它在本次绘制里的嵌套层数（顶层为 0）。"""
    depth = 0
    parent = by_id.get(wave.get("parent_wave_id"))
    while parent is not None and depth < 5:
        depth += 1
        parent = by_id.get(parent.get("parent_wave_id"))
    return depth


def _draw_labels(axes, waves, legs_by_wave, palette, upper_ids=frozenset()):
    """1/2/3 与 a/b/c 序号逐条显示在对应极值上方（高点）或下方（低点）。

    组合浪使用独立行位：wave/mono 第 1 行、leg/junction 第 2 行，mono/junction 右移两个字母。
    普通子浪仍按嵌套深度右移，上级周期使用第 2 行。
    """
    by_id = {wave["id"]: wave for wave in waves}
    for wave in waves:
        legs = legs_by_wave.get(wave["id"]) or []
        color = _visible(TIMEFRAME_COLORS.get(wave["timeframe"], palette["text"]), palette)
        if wave.get("compose"):
            mode = wave["compose_mode"]
            offset_x = 2 * LABEL_CHAR_PT if mode in ("mono", "junction") else 0.0
            offset_y = (2 if mode in ("leg", "junction") else 1) * LINE_PT
        else:
            offset_x = _label_depth(wave, by_id) * LABEL_CHAR_PT
            offset_y = LABEL_UPPER_OFFSET_PT if wave["id"] in upper_ids else LABEL_OFFSET_PT
        for leg in legs:
            if leg["seq"] == 0 or not leg["label"]:
                continue
            above = leg["kind"] == "high"
            axes.annotate(leg["label"], (_naive(leg["time"]), leg["price"]),
                          textcoords="offset points",
                          xytext=(offset_x, offset_y if above else -offset_y),
                          ha="center", va="bottom" if above else "top",
                          fontsize=7, color=color, zorder=7)


def _pattern_label(name):
    """pattern 的中文名；未注册或没有 label 时回退英文名，避免绘图报错。"""
    pattern = pt.PATTERNS.get(name)
    label = getattr(pattern, "label", None) if pattern is not None else None
    return label or str(name)


def _draw_names(axes, waves, legs_by_wave, palette, params, upper_ids=frozenset()):
    """每条波浪独立显示名字；组合 name 从结束点向右显示，按类型占第 3/4/5/6 行。"""
    by_id = {wave["id"]: wave for wave in waves}
    for wave in waves:
        legs = legs_by_wave.get(wave["id"]) or []
        if not legs:
            continue
        parts = []
        if wave.get("compose"):
            # 每个组合都有独立 id，名字逐条显示，不与其它组合合并
            if "name" in params or "pattern" in params:
                prefix = {"junction": "J", "wave": "W", "leg": "L"}.get(
                    wave.get("compose_mode"), "M")
                pattern_label = _pattern_label(wave["pattern"])
                parts.append(f"#{prefix}{wave['id']} {pattern_label}")
        else:
            if "name" in params:
                # id 与名次分行：名次为该窗口内的得分排名（R1 即第一），子浪不参与排名
                rank = "-" if wave["rank"] is None else wave["rank"]
                parts.append(f"#{wave['id']} R{rank}")
            if "pattern" in params:
                parts.append(_pattern_label(wave["pattern"]))
        if not parts:
            continue
        end = legs[-1]
        previous = legs[-2] if len(legs) > 1 else None
        # 最后一段上涨 → 结束在高点，名字写在 label 上方；下跌 → 写在 label 下方
        rising = (end["direction"] == "up") if end["direction"] else (
            previous is not None and end["price"] >= previous["price"])
        if wave.get("compose"):
            row = {"wave": 3, "mono": 4, "leg": 5, "junction": 6}[wave["compose_mode"]]
            offset = row * LINE_PT
            offset_x = 0.0
        else:
            offset = NAME_UPPER_OFFSET_PT if wave["id"] in upper_ids else NAME_OFFSET_PT
            # 子浪的名字向右让开父浪的名字
            offset_x = _label_depth(wave, by_id) * NAME_CHAR_PT
        color = _visible(TIMEFRAME_COLORS.get(wave["timeframe"], palette["text"]), palette)
        axes.annotate("\n".join(parts), (_naive(end["time"]), end["price"]),
                      textcoords="offset points",
                      xytext=(offset_x, offset if rising else -offset),
                      ha="left" if wave.get("compose") else "center",
                      va="bottom" if rising else "top",
                      fontsize=7, linespacing=1.3, color=color, zorder=8)


def snap_legs(legs, frame, timeframe):
    """把上级周期的枢轴横坐标对齐到本周期真正产生该极值的 K 线。

    上级枢轴时间是它自己那根 K 线的开盘时间，极值实际由内部某根更细的 K 线产生
    （例如 15m 06:30 的最低点在 5m 06:45）。不对齐的话同一条波浪在 5m 图上会整体左移，
    顶点落在极值 K 线左边。做法与 zigzag 合并图一致：在上级 K 线覆盖的区间内按
    high/low 取同向极值、同价取最新的一根，只改横坐标，价格仍是枢轴价格。
    """
    if not legs:
        return legs
    times = frame["open_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    values = times.to_numpy()
    span = common.tf_delta(timeframe)
    snapped = []
    for leg in legs:
        stamp = _naive(leg["time"])
        if stamp < times.iloc[0] or stamp > times.iloc[-1]:
            # 落在本页之外（上级 leg 通常比一页宽），没有可对齐的子 K 线
            snapped.append(leg)
            continue
        start = int(np.searchsorted(values, stamp.to_datetime64(), side="left"))
        end = int(np.searchsorted(values, (stamp + span).to_datetime64(), side="left"))
        window = frame.iloc[start:end]
        if window.empty:
            snapped.append(leg)
            continue
        series = window["low" if leg["kind"] == "low" else "high"].to_numpy(dtype=float)
        finder = np.argmin if leg["kind"] == "low" else np.argmax
        index = start + len(series) - 1 - int(finder(series[::-1]))
        snapped.append(dict(leg, time=frame["open_time"].iloc[index]))
    return snapped


def _ancestor_drawn(wave, by_id, drawn):
    """这条子浪的父链上至少有一条本次会画出来的波浪，才允许画它。

    子浪必须随父浪出现：父浪没被本次的 top 选中时，单独画它的子浪没有意义。
    """
    seen = set()
    parent_id = wave.get("parent_wave_id")
    while parent_id is not None and parent_id not in seen:
        if parent_id in drawn:
            return True
        seen.add(parent_id)
        parent = by_id.get(parent_id)
        parent_id = parent["parent_wave_id"] if parent else None
    return False


def _style_axes(axes, times, palette, title=None, xlabel="时间（UTC）", ylabel="price",
                legend=True):
    """统一的坐标轴样式：标题/标签/网格/图例/时间刻度。"""
    axes.set_facecolor(palette["axes"])
    if title:
        axes.set_title(title, color=palette["text"], fontsize=10)
    if xlabel:
        axes.set_xlabel(xlabel, color=palette["text"])
    if ylabel:
        axes.set_ylabel(ylabel, color=palette["text"])
    axes.grid(alpha=0.2, color=palette["grid"])
    for spine in axes.spines.values():
        spine.set_color(palette["grid"])
    if legend:
        handles, labels = axes.get_legend_handles_labels()
        if handles:
            axes.legend(loc="upper left", facecolor=palette["axes"],
                        edgecolor=palette["grid"], labelcolor=palette["text"], fontsize=8)
    _format_time_axis(axes, times, palette)


def _write_figure(figure, path, palette):
    """原子替换写出：直接覆盖旧文件时 NTFS 的“隧道效应”会让文件沿用最初的创建时间。"""
    temp = path.with_name(path.name + ".tmp")
    figure.savefig(temp, dpi=DPI, facecolor=palette["figure"], format="png")
    plt.close(figure)
    try:
        os.replace(temp, path)
    except OSError as exc:
        if temp.exists():
            temp.unlink()
        raise OSError(f"无法覆盖 {path.name}（可能正被看图程序占用）：{exc}") from exc
    logger.info("波浪图已写入 %s", path)


def _save(figure, axes, times, path, title, palette):
    figure.patch.set_facecolor(palette["figure"])
    _style_axes(axes, times, palette, title=title)
    # 标题与坐标轴文字是最后才加的，再排一次版，避免顶部标题/底部时间刻度被裁掉
    figure.tight_layout()
    _write_figure(figure, path, palette)


def _draw_figure(conn, source, config, timeframe, waves, frame, start, end,
                 path, palette, params, label, overlay=()):
    times = frame["open_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    figure, axes = plt.subplots(figsize=(16, 7))
    _draw_candles(axes, frame, times, palette)
    if "zigzag" in params:
        _draw_zigzag(axes, source, timeframe, start, end, palette)

    # 画布范围：K 线全窗 + 两端半根；上下都留空间给转折点标签与波浪名（名字可能写在低点下方）
    half = common.tf_delta(timeframe) / 2
    low, high = float(frame["low"].min()), float(frame["high"].max())
    padding = (high - low) * 0.03
    axes.set_xlim(_naive(times.iloc[0] - half), _naive(times.iloc[-1] + half))
    # 名字固定占 3~4 行（上级 5~6 行），上下留白按行数预留，避免文字被画布边缘裁掉
    axes.set_ylim(low - padding * 6, high + padding * 7)

    drawn = list(overlay) + list(waves)
    legs_by_wave = {wave["id"]: load_legs(conn, source, wave["id"]) for wave in drawn}
    # 上级周期的枢轴按开盘时间记录，画到本周期图上要对齐到真正产生极值的那根 K 线
    for wave in overlay:
        legs_by_wave[wave["id"]] = snap_legs(legs_by_wave[wave["id"]], frame,
                                              wave["timeframe"])
    parents = ({wave["id"]: load_parent(conn, source, wave) for wave in waves}
               if "rect" in params else {})

    figure.tight_layout()
    figure.canvas.draw()  # 矩形框按像素换算偏移，需要先定下坐标轴尺寸
    if "rect" in params:
        # 上级周期的 leg 框会横跨整页，只给本周期波浪画框
        _draw_rects(axes, waves, legs_by_wave, parents, frame, times, palette,
                    _rect_style(config, palette))
    # 上级波浪先画（固定 2px），本周期的波浪压在它上层；图例按来源各出一条
    if overlay:
        upper_tops = [wave for wave in overlay if wave["parent_wave_id"] is None]
        upper_kids = [wave for wave in overlay if wave["parent_wave_id"] is not None]
        _draw_wave_lines(axes, upper_tops, legs_by_wave, palette, width=2.0,
                         label=f"{overlay[0]['timeframe']} 波浪（rank=1，2px）")
        # MultiWave 的递归子浪同样要画，否则叠加时只看得到第一层；线宽按 layer 递减
        if upper_kids:
            _draw_wave_lines(axes, upper_kids, legs_by_wave, palette)
    tops = [wave for wave in waves if wave["parent_wave_id"] is None]
    kids = [wave for wave in waves if wave["parent_wave_id"] is not None]
    if kids:
        _draw_wave_lines(axes, kids, legs_by_wave, palette,
                         label=f"{timeframe} 子浪（child）")
    _draw_wave_lines(axes, tops, legs_by_wave, palette, label=f"{timeframe} 波浪")
    if "label" in params:
        _draw_labels(axes, drawn, legs_by_wave, palette,
                     upper_ids={wave["id"] for wave in overlay})
    if "name" in params or "pattern" in params:
        _draw_names(axes, drawn, legs_by_wave, palette, params,
                    upper_ids={wave["id"] for wave in overlay})

    title = (f"{config['pair']} {timeframe} 波浪 {label}"
             f"（{len(waves)} 条，K线 {len(frame)} 根）")
    _save(figure, axes, times, path, title, palette)


def _open_image(path):
    """打开图片：优先用浏览器，失败再交给系统默认程序。

    Windows 上 .png 常关联到“照片”这类 UWP 应用，从命令行激活时容易一直转圈打不开；
    浏览器能直接显示本地图片，稳定得多。
    """
    path = Path(path)
    if not path.exists():
        logger.warning("图片不存在，跳过打开: %s", path)
        return
    if webbrowser.open(path.as_uri()):
        return
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(path))
        else:
            logger.warning("没有可用的打开方式: %s", path)
    except OSError as exc:
        logger.warning("无法打开 %s: %s", path, exc)


def render_compose(conn, source, config, timeframe, params, range_spec=None):
    """把 wave_compose 里的组合波浪单独画成一张图（不与常规波浪图混在一起）。

    组合波浪不参与 rank 排名，因此不套用 --top；只要窗口内完整的组合浪全部画出。
    文件名带 _compose 后缀，可控参数与常规图一致（zigzag / label / name / pattern）。
    """
    waves = load_compose_waves(conn, timeframe)
    if not waves:
        logger.info("%s 没有组合波浪，跳过组合图", timeframe)
        return []
    bars = load_bars(config, timeframe, None, None)
    if bars.empty:
        logger.warning("%s 没有可用的 K 线", timeframe)
        return []
    delta = common.tf_delta(timeframe)
    if range_spec:
        start, end = common.parse_range(range_spec, timeframe)
        start = start or bars["open_time"].iloc[0]
        end = end or bars["open_time"].iloc[-1] + delta
        frame = bars[(bars["open_time"] >= start)
                     & (bars["open_time"] < end)].reset_index(drop=True)
        if frame.empty:
            logger.warning("范围内没有 K 线，无法画组合图")
            return []
        waves = [wave for wave in waves
                 if pd.Timestamp(wave["start_time"]) >= start
                 and pd.Timestamp(wave["end_time"]) <= end]
    else:
        frame = _centered_bars(bars, waves, page_bars(config), timeframe)
    if not waves:
        logger.info("窗口内没有完整的组合波浪，跳过组合图")
        return []

    times = frame["open_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    palette = _palette(config)
    figure, axes = plt.subplots(figsize=(16, 7))
    _draw_candles(axes, frame, times, palette)
    if "zigzag" in params:
        _draw_zigzag(axes, source, timeframe, frame["open_time"].iloc[0],
                     frame["open_time"].iloc[-1] + delta, palette)

    half = delta / 2
    low, high = float(frame["low"].min()), float(frame["high"].max())
    padding = (high - low) * 0.03
    axes.set_xlim(_naive(times.iloc[0] - half), _naive(times.iloc[-1] + half))
    axes.set_ylim(low - padding * 6, high + padding * 7)

    legs_by_wave = {wave["id"]: load_compose_legs(conn, source, wave["id"])
                    for wave in waves}
    _draw_wave_lines(axes, waves, legs_by_wave, palette,
                     label=f"{timeframe} 组合波浪（wave_compose）")
    if "label" in params:
        _draw_labels(axes, waves, legs_by_wave, palette)
    if "name" in params or "pattern" in params:
        _draw_names(axes, waves, legs_by_wave, palette, params)
    figure.tight_layout()
    figure.canvas.draw()

    window_start = frame["open_time"].iloc[0]
    window_end = frame["open_time"].iloc[-1] + delta
    tag = (f"{_naive(window_start).strftime('%Y%m%d%H%M')}"
           f"-{_naive(window_end).strftime('%Y%m%d%H%M')}")
    path = Path(common.output_paths(config)["figure_dir"]) / f"{timeframe}_{tag}_compose.png"
    title = (f"{config['pair']} {timeframe} 组合波浪"
             f"（{len(waves)} 条，K线 {len(frame)} 根）")
    _save(figure, axes, times, path, title, palette)
    return [str(path)]


def render(conn, source, config, timeframe=None, figure_ids=None, params=(), top=1,
           range_spec=None):
    """生成波浪图，返回写入的图片路径。

    - 画布 K 线数量按 zigzag 配置的 draw.bars（一张图最适合的根数）：
      未给 --range 时默认取该周期最近一页，给了 id 则让这些波浪尽量居中；
      --range 超出 1.5 页时自动按页切分成多张图；
    - timeframe 为空时：带 id 按这些波浪所属周期取最细的，不带 id 直接报错；
    - top=0 每个 leg 只画窗口基线；top=k 画每个 leg 得分第 k 名的波浪，
      该 leg 不足 k 名时用它的最后一名；k>1 时逐个出图；
    - range_spec：时间范围，两端落在 leg 中间时丢掉不完整的波浪。
    """
    params = set(params)
    palette = _palette(config)
    figure_dir = Path(common.output_paths(config)["figure_dir"])
    figure_dir.mkdir(parents=True, exist_ok=True)

    waves = load_waves(conn, timeframe, figure_ids, include_children="child" in params)
    if figure_ids:
        # 库里没有这些 id 时直接报错，否则后面取 K 线窗口会拿到空集
        found = {wave["id"] for wave in waves}
        missing = [str(wave_id) for wave_id in figure_ids if wave_id not in found]
        if missing:
            raise ValueError(f"找不到波浪 id: {','.join(missing)}")
        if not timeframe:
            # 带 id 时按这些波浪所属周期决定；跨周期取最细的（config.timeframes 越靠前越细）
            order = list(config["timeframes"])
            ids_tfs = {wave["timeframe"] for wave in waves}
            timeframe = min(ids_tfs,
                            key=lambda item: order.index(item) if item in order else len(order))
            logger.info("--figure 未指定 --timeframe，按波浪所属周期取最细的 %s", timeframe)
    elif not timeframe:
        raise ValueError("--figure 不带 id 时，必须用 --timeframe 指定绘图周期")

    other = sorted({wave["timeframe"] for wave in waves} - {timeframe})
    if other:
        logger.warning("忽略周期 %s 的波浪，本次只画 %s", ",".join(other), timeframe)
        waves = [wave for wave in waves if wave["timeframe"] == timeframe]
        if figure_ids and not waves:
            raise ValueError(
                f"指定的波浪都属于周期 {','.join(other)}，与 --timeframe {timeframe} 不一致")

    bars = load_bars(config, timeframe, None, None)
    if bars.empty:
        logger.warning("%s 没有可用的 K 线", timeframe)
        return []
    page = page_bars(config)
    delta = common.tf_delta(timeframe)

    if range_spec:
        start, end = common.parse_range(range_spec, timeframe)
        start = start or bars["open_time"].iloc[0]
        end = end or bars["open_time"].iloc[-1] + delta
        pages = _range_pages(bars, start, end, page)
        if not pages:
            logger.warning("范围内没有 K 线，无法绘图")
            return []
        logger.info("--range 切分为 %d 张图", len(pages))
    elif figure_ids:
        pages = [_centered_bars(bars, waves, page, timeframe)]
    else:
        # 未给 --range：默认取该周期最近一页（zigzag 配置的 draw.bars 根）
        pages = [bars.tail(page).reset_index(drop=True)]
        logger.info("未给 --range，默认取 %s 最近 %d 根 K 线", timeframe, len(pages[0]))

    pending = []
    multiple = len(pages) > 1
    if figure_ids:
        id_tag = "_" + "_".join(str(item) for item in figure_ids)
    else:
        id_tag = ""
    for page_no, frame in enumerate(pages, 1):
        if frame.empty:
            continue
        window_start = frame["open_time"].iloc[0]
        window_end = frame["open_time"].iloc[-1] + delta
        tag = (f"{_naive(window_start).strftime('%Y%m%d%H%M')}"
               f"-{_naive(window_end).strftime('%Y%m%d%H%M')}")
        # 多张图时在文件名最后加 page 序号；只有一张时不带 page 信息
        page_tag = f"_page{page_no}" if multiple else ""

        # 范围端点落在 leg 中间：只保留完整落在窗口内的波浪
        inside = lambda wave: (pd.Timestamp(wave["start_time"]) >= window_start
                               and pd.Timestamp(wave["end_time"]) <= window_end)
        if figure_ids:
            kept = [wave for wave in waves if inside(wave)]
        else:
            # 排名与 top 选择只针对顶层波浪，递归子浪不参与
            kept = [wave for wave in waves
                    if wave["parent_wave_id"] is None and inside(wave)]
        # --params child 时把递归子浪一起画出来（不参与排名选择）
        child_waves = ([wave for wave in waves
                        if wave["parent_wave_id"] is not None and inside(wave)]
                       if "child" in params else [])
        by_id = {wave["id"]: wave for wave in waves}

        def with_children(chosen):
            """只补上父链上已经画出来的子浪：父浪没被选中就不画它的子浪。"""
            drawn = {wave["id"] for wave in chosen}
            return chosen + [wave for wave in child_waves
                             if wave["id"] not in drawn
                             and _ancestor_drawn(wave, by_id, drawn)]

        if figure_ids:
            missing = len([wave for wave in waves if wave["parent_wave_id"] is None]) \
                - len([wave for wave in kept if wave["parent_wave_id"] is None])
            if missing:
                logger.warning("%s 窗口装不下 %d 条指定的波浪，已忽略", tag, missing)
        if not kept:
            logger.info("%s 窗口内没有完整的波浪，跳过", tag)
            continue

        if figure_ids:
            top_label = max((int(wave["rank"] or 0) for wave in kept
                             if wave["rank"] is not None), default=0)
            plans = [("_".join([timeframe, tag, f"top{top_label}"]) + id_tag + page_tag,
                      with_children(kept))]
        else:
            groups = group_windows(kept)
            ranks = [0] if int(top) == 0 else list(range(1, max(1, int(top)) + 1))
            plans = [("_".join([timeframe, tag, f"top{rank}"]) + page_tag,
                      with_children(select_top(groups, rank))) for rank in ranks]

        for label, chosen in plans:
            if not chosen:
                logger.warning("%s 没有可以绘制的波浪，跳过", label)
                continue
            path = figure_dir / f"{label}.png"
            if path.exists() and "delete" not in params:
                logger.info("%s 已存在，跳过（--params 加 delete 可重建）", path.name)
                continue
            pending.append((label, chosen, path, frame, window_start, window_end))

    # --params up：叠加更粗一个周期的 rank=1 波浪（画线，不画 leg 框，避免大框盖住 K 线）
    order = list(config["timeframes"])
    upper = []
    upper_tf = None
    if "up" in params:
        if timeframe in order and order.index(timeframe) + 1 < len(order):
            upper_tf = order[order.index(timeframe) + 1]
            tops = [wave for wave in load_waves(conn, upper_tf) if wave["rank"] == 1]
            # MultiWave 的详细结构在子浪行里（parent_wave_id 指向本浪），一并取出才能画出各层
            children = load_children(conn, [wave["id"] for wave in tops])
            upper = tops + children
            logger.info("叠加 %s 的 rank=1 波浪 %d 条（含子浪 %d 条）",
                        upper_tf, len(tops), len(children))
        else:
            logger.warning("%s 没有更粗的周期，--params up 不叠加", timeframe)

    # --params wavecompose：组合波浪单独出一张图，不参与上面的 rank / 分页逻辑
    compose_figures = (render_compose(conn, source, config, timeframe, params, range_spec)
                       if "wavecompose" in params else [])

    if not pending:
        return compose_figures

    written = []
    for label, chosen, path, frame, window_start, window_end in pending:
        # 与当前窗口有交集的上级波浪都画（粗周期的一条 leg 通常比一页更宽）
        overlay = [wave for wave in upper
                   if pd.Timestamp(wave["start_time"]) < window_end
                   and pd.Timestamp(wave["end_time"]) > window_start]
        _draw_figure(conn, source, config, timeframe, chosen, frame, window_start, window_end,
                     path, palette, params, label, overlay)
        written.append(str(path))
    written.extend(compose_figures)

    if "open" in params:
        for path in written:
            _open_image(path)
    return written


def _forecast_paths(rows):
    """从 path_json 解析每个候选的完整点序列。"""
    paths = []
    for row in rows:
        raw = row.get("path_json")
        paths.append(json.loads(raw) if raw else [])
    return paths


def _forecast_series(config, timeframe, bars, paths):
    """预测图的公共横轴：历史 K 线与预测区边界，密度与常规图一致。"""
    delta = common.tf_delta(timeframe)
    page = page_bars(config)
    last_bar = bars["open_time"].iloc[-1]
    # 预测区右边界：实际画出的最后一个预测枢轴之后再留 30 根给“波浪名”；
    # 终点区间上界是可行采样的外沿，可能远晚于实际画出的路径，不用它当右边界。
    latest = last_bar
    for path in paths:
        if path:
            latest = max(latest, _stamp(path[-1]["time"]))
    forecast_end = latest + delta * 30
    span = (_naive(forecast_end) - _naive(last_bar)).total_seconds()
    n_forecast = max(int(np.ceil(span / delta.total_seconds())), 6)
    n_hist = max(page - n_forecast, 60)
    history = bars.tail(n_hist).reset_index(drop=True)
    times = history["open_time"].dt.tz_convert("UTC").dt.tz_localize(None)
    return history, times, delta, forecast_end


def _forecast_base(axes, source, config, timeframe, history, times, delta, forecast_end,
                   palette):
    """公共底座：K 线、zigzag 细线、横轴范围。"""
    _draw_candles(axes, history, times, palette)
    _draw_zigzag(axes, source, timeframe, history["open_time"].iloc[0],
                 history["open_time"].iloc[-1] + delta, palette)
    axes.set_xlim(_naive(times.iloc[0] - delta / 2), _naive(forecast_end))


def _forecast_legs(path):
    """最后一个已确认枢轴之后的部分：第一个点 + legs_needed 个预测枢轴。"""
    split = 0
    for index, point in enumerate(path):
        if not point.get("predicted", point.get("id") is None):
            split = index
    return path[split:]


def _forecast_chain(axes, path, timeframe, palette):
    """已确认的腿链：实线，作为预测的起点（各候选共用同一段）。"""
    prefix = [point for point in path
              if not point.get("predicted", point.get("id") is None)]
    if not prefix:
        return
    chain_x = [_naive(_stamp(point["time"])) for point in prefix]
    chain_y = [float(point["price"]) for point in prefix]
    axes.plot(chain_x, chain_y, color=palette["text"], linewidth=1.6, zorder=5,
              label=f"{timeframe} 已确认腿（{len(prefix) - 1} 条）")


def _forecast_label(row):
    """候选波型的中文名；未注册时回退英文名。"""
    return pt.PATTERNS[row["pattern"]].label if row["pattern"] in pt.PATTERNS \
        else row["pattern"]


def _draw_forecast_wave(axes, position, row, path, palette):
    """画一条候选预测波浪（1px 虚线 + 名字），返回它的颜色；路径不足时返回 None。"""
    color = FORECAST_COLORS[position % len(FORECAST_COLORS)]
    label = _forecast_label(row)
    legs = _forecast_legs(path)
    if len(legs) < 2:
        return None
    line_x = [_naive(_stamp(point["time"])) for point in legs]
    line_y = [float(point["price"]) for point in legs]
    axes.plot(line_x, line_y, color=color, linewidth=1.0, linestyle="--", zorder=6,
              label=f"#{position + 1} {label} {row['weight']:.0%}"
                    f"（还差 {row['legs_needed']} 腿）")
    # 名字从该候选最后一个预测枢轴向右 left 对齐；多个候选终点重叠时按名次上下错开
    end_x, end_y = line_x[-1], line_y[-1]
    shift = 6 + (position // 2) * 10
    up = position % 2 == 0
    axes.annotate(f"#{position + 1} {label} {row['weight']:.0%}",
                  (end_x, end_y), textcoords="offset points",
                  xytext=(8, shift if up else -shift), ha="left",
                  va="bottom" if up else "top",
                  fontsize=7, color=color, zorder=8,
                  bbox={"boxstyle": "round,pad=0.15", "facecolor": palette["axes"],
                        "edgecolor": "none", "alpha": 0.55})
    return color


def _forecast_ylim(axes, history, rows, paths):
    """纵轴范围：历史 K 线 + 实际画出的路径 + 下一枢轴区间 + 否定价。"""
    low, high = float(history["low"].min()), float(history["high"].max())
    for row, path in zip(rows, paths):
        for point in path:
            low, high = min(low, float(point["price"])), max(high, float(point["price"]))
        low = min(low, float(row["next_price_lo"]), float(row["invalidate_price"]))
        high = max(high, float(row["next_price_hi"]), float(row["invalidate_price"]))
    padding = (high - low) * 0.06
    axes.set_ylim(low - padding * 4, high + padding * 4)


def _draw_invalidations(axes, invalidation):
    """否定价：相同价格合并成一条点线，标注列出所有共用它的候选。"""
    for group_index, group in enumerate(sorted(invalidation.values(),
                                               key=lambda item: item["price"])):
        price = group["price"]
        first_position, first_label, color = group["members"][0]
        others = " / ".join(f"#{position + 1} {label}"
                            for position, label, _ in group["members"][1:])
        text = f"#{first_position + 1} 否定 {price:.1f} {first_label}"
        if others:
            text += f" / {others}"
        # 标注放到左侧相对空旷的区域，并写明是哪条（几条）预测波浪的否定价
        axes.axhline(price, color=color, linewidth=0.8, linestyle=":", alpha=0.6, zorder=2)
        invalidate_shift = 3 + (group_index // 2) * 9
        invalidate_up = group_index % 2 == 0
        axes.annotate(text, (axes.get_xlim()[0], price),
                      textcoords="offset points",
                      xytext=(4, invalidate_shift if invalidate_up else -invalidate_shift),
                      ha="left", va="bottom" if invalidate_up else "top",
                      fontsize=6, color=color, alpha=0.9, zorder=8)


def render_forecast(conn, source, config, timeframe, forecasts, top=3):
    """把 waveforecast 的候选波型单独画成一张图（实线历史 + 虚线预测）。

    - K 线密度与常规图一致：一张图仍是 draw.bars 根 K 线的宽度，右侧只按预测段
      需要的根数延长画布，避免少量 K 线被拉伸得比其它图稀疏；
    - 已确认的腿链画实线；每个候选波型按 path_json 从最后一个已确认枢轴起画出
      legs_needed 条 1px 虚线腿（每个预测枢轴一个折点），而不是笼统地连到终点；
    - 预测波浪名从该候选最后一个预测枢轴向右 left 对齐，重叠时上下错开；
      右侧额外留出名字宽度，让预测部分整体更居中；
    - 否定价格用点线标出，提示写在左侧并带上是哪条预测波浪的否定价。
    文件名形如 15m_202612230400-202612230730_forecast.png，与常规图、组合图分开。
    """
    if not forecasts:
        logger.info("%s 没有预测结果，跳过预测图", timeframe)
        return []

    rows = sorted(forecasts, key=lambda item: item["weight"], reverse=True)
    rows = rows[:max(int(top), 1)]
    bars = load_bars(config, timeframe, None, None)
    if bars.empty:
        logger.warning("%s 没有可用的 K 线，无法画预测图", timeframe)
        return []

    paths = _forecast_paths(rows)
    history, times, delta, forecast_end = _forecast_series(config, timeframe, bars, paths)
    palette = _palette(config)
    figure, axes = plt.subplots(figsize=(16, 7))
    _forecast_base(axes, source, config, timeframe, history, times, delta, forecast_end,
                   palette)
    _forecast_ylim(axes, history, rows, paths)
    _forecast_chain(axes, next((path for path in paths if path), []), timeframe, palette)

    # 多个候选的否定价可能完全相同；按价格分组，最后每个价格只画一条线并列出所有候选
    invalidation = {}
    for position, (row, path) in enumerate(zip(rows, paths)):
        color = _draw_forecast_wave(axes, position, row, path, palette)
        if color is None:
            continue
        price = float(row["invalidate_price"])
        group = invalidation.setdefault(round(price, 6), {"price": price, "members": []})
        group["members"].append((position, _forecast_label(row), color))
    _draw_invalidations(axes, invalidation)

    window_start = _stamp(rows[0]["window_start"])
    window_end = _stamp(rows[0]["window_end"])
    tag = (f"{_naive(window_start).strftime('%Y%m%d%H%M')}"
           f"-{_naive(window_end).strftime('%Y%m%d%H%M')}")
    path_out = Path(common.output_paths(config)["figure_dir"]) / \
        f"{timeframe}_{tag}_forecast.png"
    title = (f"{config['pair']} {timeframe} 波浪预测（top{len(rows)}，"
             f"上级 {rows[0]['parent_tf']}，as_of {rows[0]['as_of']}）")
    _save(figure, axes, times, path_out, title, palette)
    return [str(path_out)]


def render_forecast_grid(conn, source, config, timeframe, forecasts, top=3, columns=2):
    """把 top 个候选波型画进同一个图片文件：每个候选一个小的 K 线子图。

    每行 columns 个（默认 2 个），例如 5 个候选就是 3 行、最后一行的多余位置留空。
    子图共用同一段 K 线与横轴，只画该候选自己的虚线路径与否定价。
    文件名形如 15m_202612230400-202612230730_forecast_multi.png。
    """
    if not forecasts:
        logger.info("%s 没有预测结果，跳过预测图", timeframe)
        return []

    rows = sorted(forecasts, key=lambda item: item["weight"], reverse=True)
    rows = rows[:max(int(top), 1)]
    bars = load_bars(config, timeframe, None, None)
    if bars.empty:
        logger.warning("%s 没有可用的 K 线，无法画预测图", timeframe)
        return []

    paths = _forecast_paths(rows)
    history, times, delta, forecast_end = _forecast_series(config, timeframe, bars, paths)
    palette = _palette(config)

    count = len(rows)
    columns = max(int(columns), 1)
    line_count = int(np.ceil(count / columns))
    figure, grid = plt.subplots(line_count, columns,
                                figsize=(15, 3.6 * line_count), squeeze=False)
    figure.patch.set_facecolor(palette["figure"])
    for index in range(line_count * columns):
        axes = grid[index // columns][index % columns]
        if index >= count:
            axes.axis("off")                       # 最后一行不足 columns 个时留空
            continue
        row, path = rows[index], paths[index]
        _forecast_base(axes, source, config, timeframe, history, times, delta,
                       forecast_end, palette)
        _forecast_ylim(axes, history, [row], [path])
        _forecast_chain(axes, path, timeframe, palette)
        color = _draw_forecast_wave(axes, index, row, path, palette)
        if color is not None:
            price = float(row["invalidate_price"])
            _draw_invalidations(axes, {round(price, 6): {
                "price": price, "members": [(index, _forecast_label(row), color)]}})
        _style_axes(axes, times, palette,
                    title=f"#{index + 1} {_forecast_label(row)} {row['weight']:.0%}"
                          f"（还差 {row['legs_needed']} 腿）",
                    xlabel=None, legend=False)

    window_start = _stamp(rows[0]["window_start"])
    window_end = _stamp(rows[0]["window_end"])
    tag = (f"{_naive(window_start).strftime('%Y%m%d%H%M')}"
           f"-{_naive(window_end).strftime('%Y%m%d%H%M')}")
    path_out = Path(common.output_paths(config)["figure_dir"]) / \
        f"{timeframe}_{tag}_forecast_multi.png"
    figure.suptitle(f"{config['pair']} {timeframe} 波浪预测（top{count}，"
                    f"上级 {rows[0]['parent_tf']}，as_of {rows[0]['as_of']}）",
                    color=palette["text"], fontsize=12)
    figure.tight_layout()
    _write_figure(figure, path_out, palette)
    return [str(path_out)]
