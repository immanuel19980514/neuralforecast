"""tools/wave/waveforecast.py —— 用现有 pattern 规则枚举“未完成波浪”可能演化出的形态。

用法：
    python tools/wave/waveforecast.py --timeframe 15m                    # 只预测，不输出图片
    python tools/wave/waveforecast.py --timeframe 15m --figure single --top 8
    python tools/wave/waveforecast.py --timeframe 15m --figure multi --top 5
    python tools/wave/waveforecast.py --timeframe 15m --test             # 只计算，不写 wave_forecast

思路（纯规则，不引入 AI）：
    上级（如 30m）的未确认 leg 给出本轮波浪的时间容器，本级（如 15m）已确认的枢轴链
    给出已经走完的腿。对每个候选波型，枚举“下一个枢轴”的价格与时间，其余腿按典型
    斐波那契比例补齐，跑波型自己的 hard/soft 规则：
      - hard 不过 → 该采样点被淘汰；
      - hard 通过 → 记录价格/时间可行点，并用 soft 得分排序。

    输出每个候选波型的：相对权重、还差几条腿、下一枢轴价格/时间区间、波型终点区间，
    以及“否定价格”（价格越过该值即说明这条腿已经超出该波型允许的范围）。
    n 浪波型一律取能构成合法波浪的最小浪数（≥3 的奇数），固定浪数的波型用它自己的
    浪数，因此每种 pattern 只有一个“还差几条腿”，需要补几条腿就画几条预测腿。
    同族波型（extends 链：通用 → 特化）同时命中时只保留更特化的那个，
    例如 zigzag_3 命中后，链上的 zigzag_n 直接去掉，不看分数高低。

“波型终点必须等 zigzag 确认后才承认”：
    本级未确认枢轴不作为波型的终点参与规则匹配（已完成的腿全部来自 is_confirmed = 1），
    但它已经形成，因此下一个预测枢轴的时间必须不早于它，价格也要进入候选。

窗口口径：
    - 起点 = 上级最后一个已确认枢轴的时间（即新一轮上级 leg 的起点），本级腿链从窗口内
      第一个与上级起点 kind 相同的已确认枢轴开始；
    - 终点 = 上级未确认枢轴的时间；上级没有未确认 leg 时用最新已收盘 K 线时间。
      上级 leg 可能继续延伸，时间采样窗口会额外向后放宽，保证能补完剩余腿。
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chart  # noqa: E402
import common  # noqa: E402
import db  # noqa: E402
import patterns as pt  # noqa: E402

logger = logging.getLogger("waveforecast")

# 采样密度：先按价格扫，再在可行价格区间内按时间扫
PRICE_SAMPLES = 24
TIME_SAMPLES = 8
# 补齐剩余腿时的典型比例（斐波那契收缩 / 等长 / 扩张）
RATIO_TEMPLATES = (0.618, 1.0, 1.272, 1.618)
# 最多预测到 7 浪：更长的结构样本太少，且输出没有可操作价值
MAX_TARGET_LEGS = 7


# --------------------------------------------------------------------------- 基础


def _stamp(value):
    """统一成 UTC 时区的时间；字符串、Timestamp 都接受。"""
    stamp = pd.Timestamp(value)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def _load_pivots(source, timeframe, confirmed):
    """读取某周期的已确认 / 未确认枢轴，按时间排序。"""
    rows = source.execute(
        """SELECT id, kind, pivot_time, price, probability FROM pivot
           WHERE timeframe = ? AND is_confirmed = ? ORDER BY pivot_time, id""",
        (timeframe, 1 if confirmed else 0)).fetchall()
    return [{
        "id": int(row["id"]),
        "kind": row["kind"],
        "time": _stamp(row["pivot_time"]),
        "price": float(row["price"]),
        "probability": row["probability"],
    } for row in rows]


def _clean(points):
    """同类相邻只保留更极端者（与 detect._clean 一致）。"""
    cleaned = []
    for point in points:
        if cleaned and cleaned[-1]["kind"] == point["kind"]:
            more_extreme = (point["price"] > cleaned[-1]["price"]
                            if point["kind"] == "high"
                            else point["price"] < cleaned[-1]["price"])
            if more_extreme:
                cleaned[-1] = point
            continue
        cleaned.append(point)
    return cleaned


def _now(config, timeframe, bars):
    """本级最新已收盘 K 线的时间，作为没有上级未确认 leg 时的窗口终点。"""
    if bars is not None and len(bars):
        return _stamp(bars["open_time"].iloc[-1]) + common.tf_delta(timeframe)
    return pd.Timestamp.now(tz="UTC").floor(f"{common.TIMEFRAME_MINUTES[timeframe]}min")


def _complete(points, target_legs, ratio):
    """按典型比例补齐剩余腿，返回完整点序列（不改动入参）。"""
    points = list(points)
    while len(points) - 1 < target_legs:
        left, right = points[-2], points[-1]
        length = abs(right["price"] - left["price"])
        duration = right["time"] - left["time"]
        step = max(length * ratio, 1e-9)
        side = -1 if right["kind"] == "high" else 1
        points.append({
            "id": None,
            "kind": "low" if side < 0 else "high",
            "time": right["time"] + duration * max(ratio, 0.2),
            "price": float(right["price"] + side * step),
        })
    return points


def _try_pattern(pattern, chain, target_legs, next_kind, price, stamp, cfg, category, degree):
    """在一个价格/时间采样点上试所有补齐模板，返回 (metrics, 完整点序列)。"""
    next_point = {"id": None, "kind": next_kind, "time": stamp, "price": float(price)}
    best = None
    for ratio in RATIO_TEMPLATES:
        points = _complete(list(chain) + [next_point], target_legs, ratio)
        try:
            wave = pt.PolyWave.from_points(points, cfg, category=category, degree=degree)
        except (ValueError, TypeError):
            continue
        metrics = wave.evaluate(pattern)
        if metrics is None:
            continue
        if best is None or metrics["score"] > best[0]["score"]:
            best = (metrics, points)
    return best


def _scan(pattern, chain, target_legs, next_kind, prices, times, cfg, category, degree):
    """先扫价格、再在可行价格区间内扫时间，返回可行域与最高得分。"""
    mid_time = times[len(times) // 2]
    feasible_prices = []
    best = None
    for price in prices:
        hit = _try_pattern(pattern, chain, target_legs, next_kind, price, mid_time,
                           cfg, category, degree)
        if hit is None:
            continue
        feasible_prices.append(float(price))
        if best is None or hit[0]["score"] > best[0]["score"]:
            best = hit
    if not feasible_prices:
        return None

    mid_price = float(np.mean([min(feasible_prices), max(feasible_prices)]))
    feasible_times = []
    terminals = []
    for stamp in times:
        hit = _try_pattern(pattern, chain, target_legs, next_kind, mid_price, stamp,
                           cfg, category, degree)
        if hit is None:
            continue
        feasible_times.append(stamp)
        terminals.append(hit[1][-1])
        if best is None or hit[0]["score"] > best[0]["score"]:
            best = hit
    if not feasible_times:
        # 价格可行但时间全部不可行：理论上不会发生（时间只影响时长得分，不影响 hard 规则）
        feasible_times = list(times)
    if not terminals:
        terminals = [best[1][-1]]
    return {
        "metrics": best[0],
        "points": best[1],
        "prices": feasible_prices,
        "times": feasible_times,
        "terminals": terminals,
    }


# --------------------------------------------------------------------------- 预测


def _parent_state(parent_confirmed, parent_pending):
    """上级状态：最后一条已确认 leg 的起点 + 未确认 leg 的终点（可能没有）。"""
    if not parent_confirmed:
        return None
    last = parent_confirmed[-1]
    pending = parent_pending[-1] if parent_pending else None
    return {
        "last": last,
        "pending": pending,
        "start": last["time"],
        "end": pending["time"] if pending is not None else None,
        "probability": float(pending["probability"] or 0.0) if pending is not None else None,
    }


def _leg_bonus(legs_needed, parent_probability):
    """上级未确认 leg 快完成时，偏好本级也快完成（腿数少）的波型。"""
    if parent_probability is None:
        return 1.0
    edge = (parent_probability - 0.5) * 2.0          # -1 ~ 1
    return 1.0 + (0.35 if legs_needed == 1 else -0.15) * edge


def _prior_weight(name, counts):
    """历史波型频率做先验：没有识别结果时全部取 1。"""
    if not counts:
        return 1.0
    top = max(counts.values())
    return 1.0 if not top else 0.5 + 0.5 * counts.get(name, 0) / top


def forecast(conn, source, config, timeframe, bars=None, max_legs=MAX_TARGET_LEGS):
    """计算一批预测结果（未归一化的 weight，由调用方归一化）。"""
    waves_cfg = config["waves"]
    pt.configure(waves_cfg)
    degree = common.timeframe_degree(config, timeframe)[0]

    ordered = list(config["timeframes"])
    index = ordered.index(timeframe)
    if index + 1 >= len(ordered):
        logger.warning("%s 没有更粗的上级周期，无法给出上级未确认 leg 的约束", timeframe)
        return []
    parent_tf = ordered[index + 1]

    child_confirmed = _load_pivots(source, timeframe, True)
    parent_confirmed = _load_pivots(source, parent_tf, True)
    parent_pending = _load_pivots(source, parent_tf, False)

    parent = _parent_state(parent_confirmed, parent_pending)
    if parent is None:
        logger.warning("%s 没有已确认枢轴，无法定位上级 leg 窗口", parent_tf)
        return []
    window_start = parent["start"]
    # 上级未确认枢轴记录的是它所在 K 线的开盘时间，真实极值可能落在下一根，
    # 与 detect 的窗口口径一致：上界再延一个上级周期
    window_end = (parent["end"] + common.tf_delta(parent_tf)) if parent["end"] else \
        _now(config, timeframe, bars)
    if window_end <= window_start:
        window_end = window_start + common.tf_delta(parent_tf) * 2

    child_pending = _load_pivots(source, timeframe, False)
    pending = child_pending[-1] if child_pending else None

    inside = [point for point in child_confirmed
              if window_start <= point["time"] <= window_end]
    # 本轮波浪必须从上级 leg 的起点开始，且起点的 kind 要与上级 leg 起点一致：
    # 上级低点起步的 leg，本级也应该从低点起步。窗口内若先出现反向枢轴，
    # 说明它是上一段结构的尾巴，跳过它直到找到与上级起点同向的枢轴。
    start_kind = parent["last"]["kind"]
    while inside and inside[0]["kind"] != start_kind:
        inside = inside[1:]
    chain = _clean(inside)
    if len(chain) > 9:
        chain = chain[-9:]
    legs_done = len(chain) - 1
    if legs_done < 1:
        logger.info("%s 窗口内已确认腿数 %d，不足以预测（至少 1 条）", timeframe, legs_done)
        return []

    last = chain[-1]
    next_kind = "low" if last["kind"] == "high" else "high"
    sign = -1 if next_kind == "low" else 1
    prev_length = abs(last["price"] - chain[-2]["price"])
    min_step = max(prev_length * float(waves_cfg.get("min_leg_ratio", 0.1)), 1e-9)
    max_step = max(prev_length * min(float(waves_cfg.get("max_leg_ratio", 6.0)), 4.0),
                   min_step * 2)
    prices = np.linspace(last["price"] + sign * min_step,
                         last["price"] + sign * max_step, PRICE_SAMPLES)
    # 本级未确认枢轴虽然不能作为浪的端点，但它已经形成，下一个枢轴不可能出现在它之前；
    # 它的价格也必须进入候选，否则“未确认枢轴确认后直接成为下一枢轴”的情况会被漏掉。
    if pending is not None:
        if (float(pending["price"]) - last["price"]) * sign > 0:
            prices = np.append(prices, float(pending["price"]))

    delta = common.tf_delta(timeframe)
    first_time = last["time"] + delta
    if pending is not None and pending["time"] > first_time:
        first_time = pending["time"]
    # 上级未确认 leg 可能继续延伸，预测采样窗口至少覆盖补齐剩余腿所需的时间；
    # window_end 仍保留上级 leg 的窗口口径（落库/文件名用），扫描用 scan_end。
    scan_end = max(window_end, first_time + delta * (max_legs * 2 + 2))
    times = list(pd.date_range(first_time, scan_end, periods=TIME_SAMPLES))

    direction = "up" if chain[1]["price"] > chain[0]["price"] else "down"
    # n 浪波型取“能构成合法波浪的最小浪数”（≥3 的奇数）；固定浪数的波型用它自己的浪数。
    # 这样每种 pattern 只有一种腿数，legs_needed 就是真正要补的腿数。
    minimal = max(3, legs_done + 1)
    if minimal % 2 == 0:
        minimal += 1
    counts = db.pattern_counts(conn, timeframe)
    names = list(waves_cfg.get("patterns") or [])
    if not names:
        names = [name for name in pt.PATTERNS if name not in ("mono", "fractal")]

    as_of = common.utc_iso(pd.Timestamp.now(tz="UTC"))

    rows = []
    for name in names:
        pattern = pt.PATTERNS.get(name)
        if pattern is None:
            continue
        if pattern.leg_count is not None:
            target_legs = int(pattern.leg_count)
            if target_legs <= legs_done or target_legs > max_legs:
                continue
        else:
            target_legs = minimal
            if target_legs > max_legs:
                continue
        if target_legs < getattr(pattern, "min_legs", 1):
            continue
        category = pattern.category if pattern.category in ("impulse", "corrective") else "corrective"
        hit = _scan(pattern, chain, target_legs, next_kind, prices, times,
                    waves_cfg, category, degree)
        if hit is None:
            continue
        metrics = hit["metrics"]
        legs_needed = target_legs - legs_done
        price_lo, price_hi = float(min(hit["prices"])), float(max(hit["prices"]))
        time_lo = min(hit["times"])
        time_hi = max(hit["times"])
        terminal_prices = [point["price"] for point in hit["terminals"]]
        terminal_times = [point["time"] for point in hit["terminals"]]
        if next_kind == "low":
            invalidate_price, invalidate_side = price_lo, "below"
        else:
            invalidate_price, invalidate_side = price_hi, "above"
        weight = (float(metrics["score"]) ** 3
                  * _prior_weight(name, counts)
                  * _leg_bonus(legs_needed, parent["probability"]))
        # path_json 是该预测波型的完整点序列：已确认腿链 + 预测出来的 legs_needed 个枢轴，
        # 点数 = target_legs + 1，绘图直接按它画虚线
        predicted = [{
            "id": point["id"],
            "kind": point["kind"],
            "time": common.utc_iso(point["time"]),
            "price": float(point["price"]),
            "predicted": point["id"] is None,
        } for point in hit["points"]]
        rows.append({
            "timeframe": timeframe,
            "parent_tf": parent_tf,
            "as_of": as_of,
            "direction": direction,
            "start_pivot_id": int(chain[0]["id"]),
            "last_pivot_id": int(last["id"]),
            "legs_done": legs_done,
            "target_legs": target_legs,
            "legs_needed": legs_needed,
            "pattern": name,
            "weight": float(weight),
            "soft_score": metrics.get("score"),
            "price_score": metrics.get("price_score"),
            "duration_score": metrics.get("duration_score"),
            "next_kind": next_kind,
            "next_price_lo": price_lo,
            "next_price_hi": price_hi,
            "next_time_lo": common.utc_iso(time_lo),
            "next_time_hi": common.utc_iso(time_hi),
            "terminal_price_lo": float(min(terminal_prices)),
            "terminal_price_hi": float(max(terminal_prices)),
            "terminal_time_lo": common.utc_iso(min(terminal_times)),
            "terminal_time_hi": common.utc_iso(max(terminal_times)),
            "invalidate_price": float(invalidate_price),
            "invalidate_side": invalidate_side,
            "parent_pending_id": int(parent["pending"]["id"]) if parent["pending"] else None,
            "parent_pending_probability": parent["probability"],
            "window_start": common.utc_iso(window_start),
            "window_end": common.utc_iso(window_end),
            "path_json": json.dumps(predicted, ensure_ascii=False),
        })

    # 同族波型（extends 链：通用 → 特化）同时命中时，只保留更特化的那个。
    # 例如 zigzag_3 命中后，链上的 zigzag_n 直接去掉，不看分数高低；
    # 特化波型通常浪数更多，这样也避免了通用模板用更短的结构抢占候选。
    kept = set(pt.most_specific([row["pattern"] for row in rows]))
    rows = [row for row in rows if row["pattern"] in kept]

    total = sum(row["weight"] for row in rows)
    if total > 0:
        for row in rows:
            row["weight"] = row["weight"] / total
    rows.sort(key=lambda item: item["weight"], reverse=True)
    return rows


# --------------------------------------------------------------------------- 入口


def run(config_path, timeframe, top=3, test=False, figure="no"):
    """预测指定周期，写出 wave_forecast；figure 控制预测图的输出方式。"""
    config = common.load_config(config_path)
    paths = common.output_paths(config)
    common.ensure_dirs(paths)
    common.setup_logging(config, paths, logger, "waveforecast")

    if timeframe not in config["timeframes"]:
        raise ValueError(
            f"--timeframe 必须在 config.timeframes 中，可选 {list(config['timeframes'])}")
    if figure not in ("no", "single", "multi"):
        raise ValueError(f"--figure 只支持 no / single / multi，收到 {figure!r}")

    conn = db.connect(paths["database"])
    source = db.connect_source(common.source_database(config), readonly=True)
    try:
        bars = chart.load_bars(config, timeframe, None, None)
        rows = forecast(conn, source, config, timeframe, bars=bars)
        if not rows:
            logger.info("%s 没有可用的预测结果", timeframe)
            return {"forecast": 0, "figures": []}

        if test:
            logger.info("--test：跳过写库，仅保留内存结果")
        else:
            db.replace_forecast(conn, timeframe, rows[0]["as_of"], rows)

        if figure == "no":
            figures = []
        elif figure == "multi":
            figures = chart.render_forecast_grid(conn, source, config, timeframe, rows,
                                                 top=top)
        else:
            figures = chart.render_forecast(conn, source, config, timeframe, rows, top=top)
        logger.info("%s 预测完成：%d 条候选；前 %d 名：%s", timeframe, len(rows), min(top, len(rows)),
                    "; ".join(f"#{position + 1} {row['pattern']}"
                              f"({row['legs_needed']}腿,{row['weight']:.0%})"
                              for position, row in enumerate(rows[:top])))
        return {"forecast": len(rows), "figures": figures, "test": bool(test)}
    finally:
        common.close_logging(logger)
        source.close()
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="基于规则枚举的波浪形态预测")
    parser.add_argument("--config",
                        default=str(Path(__file__).resolve().parent / "config.json"),
                        help="配置文件路径，默认 tools/wave/config.json")
    parser.add_argument("--timeframe", required=True,
                        help="要预测的周期，如 15m；上级取 config.timeframes 里的下一个更粗周期")
    parser.add_argument("--test", action="store_true",
                        help="只计算，不写 wave_forecast")
    parser.add_argument("--figure", choices=("no", "single", "multi"), default="no",
                        help="预测图输出：no=不输出（默认），single=所有候选画在同一张 K 线图，"
                             "multi=每个候选一个小 K 线图放在同一个图片文件")
    parser.add_argument("--top", type=int, default=3,
                        help="预测图输出的前 N 名高概率波型（默认 3）")
    args = parser.parse_args(argv)

    run(args.config, args.timeframe, top=args.top, test=args.test, figure=args.figure)


if __name__ == "__main__":
    main()
