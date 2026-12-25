"""tools/wave/wavecompose.py —— 把本级波浪与上下级 leg 组合成候选波浪，写入 wave_compose。

用法：
    python tools/wave/wavecompose.py --timeframe 15m
    python tools/wave/wavecompose.py --timeframe 15m --range 202612180000-202612200000
    python tools/wave/wavecompose.py --timeframe 15m --test     # 只计算、打印日志，不写数据库

功能：
    原有的wave识别都是基于leg内的wave，现在需要考虑跨leg的wave。
    一种是多个leg下的子浪，以连接点为中心，向两边扩展，识别出新的波型。目前只识别3-5-7这3种，更长的忽略
    一种是上级的leg和leg下级的子浪联合识别。现在leg下级的子浪只是顶层wave，而不是所有的枢轴点
        1种是以顶层wave为核心，向前/向后 增加2个leg，进行识别。更多的还可以增加4-6-8等更多的leg。以及权wave改为半wave
        2种是以上级leg为核心，以1或2个leg为核心，增加顶层wave的前2个/或1个子leg，组成3浪来识别。还可以以3-4-5个leg为核心，增加顶层更多的子leg来组成更多浪来识别
        其中，连续的mono浪，取2-4-6与顶层wave组合识别是一种特别的，常见的特例

    以上功能是为了发现更多的波浪，要求都大于 config.waves.compose_threshold（默认 0.6）时，
    才写入 wave_compose / wave_compose_pivot。
    实际上这个功能用处不大，这样会将不同量级的leg组合，能真正有用的波浪少。

    wave / leg 组合构造前，上级枢轴时间先在本级 K 线覆盖的上级周期内按 high/low
    对齐到真实极值时间（同价取最新一根）；原始上级时间仍只用于判断 wave 所属 leg。

流程：
1. 从 wave.sqlite 读取指定周期（本级）在上级每个 leg 窗口，以及每个 leg 窗口内已识别的顶层 wave（可能多个）；
2. 功能1（wave）：逐个取这些顶层 wave，在它所属 leg 的前面增加两个上级 leg，同时在后面
   增加两个上级 leg；向前、向后各自独立尝试、互不影响。增加的两条 leg 直接并入原波浪：
   - 顶级 wave 是 PolyWave：把两条上级 leg 的端点接进点序列，得到腿数 +2 的 PolyWave
     （3 浪 → 5 浪）；
   - 顶级 wave 是 MultiWave：把两条上级 leg 作为两个 MonoWave 子浪追加，得到子浪数 +2 的
     MultiWave（3 子浪 → 5 子浪），原内部子浪结构不变；
3. 任一方向命中波型且得分大于 config.waves.compose_threshold（默认 0.6）时，
   把这个组合波浪写入 wave_compose / wave_compose_pivot，
   compose_mode='wave'，category 沿用种子 wave 自己的 category；
4. 组合波浪（写入 wave_compose / wave_compose_pivot，每轮先按 --range 删除旧行再重建，
   引用已升级到上级的枢轴的行会被剔除）：
5. 功能2（mono）：本级连续首尾相接的多个MonoWave 按 N=2/4/6 与紧邻的顶层 wave 组合
     （PolyWave 扩点序列、MultiWave 追加 mono 子浪），写入 compose_mode='mono'；
     category 沿用种子 wave 自己的 category；
6. 功能3（leg）：以上级 1 条或 2 条 leg 为核心，邻居 leg 的本级 wave 必须是非 mono，
     取靠近核心的 2 条（核心是 1 leg）或 1 条（核心是 2 leg）子 leg 与之拼成 3 浪 PolyWave，
     写入 compose_mode='leg'，category 与核心 leg 一致（用核心第一条 leg 的类别）；
7. 功能4（junction）：相邻两条非 mono 浪（每个上级 leg 对应的本级 PolyWave / MultiWave）
     的连接枢轴，按前 b 浪 / 后 a 浪（b+a=3/5/7，并试反向）扩展成 PolyWave，
     写入 compose_mode='junction'，category 取命中波型自己的类别（可能是 both）；

8. --test 只计算和写日志，不修改数据库。
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import chart  # noqa: E402
import common  # noqa: E402
import db  # noqa: E402
import detect  # noqa: E402
import patterns as pt  # noqa: E402

logger = logging.getLogger("wavecompose")


def _load_parent_pivots(source, timeframe):
    """读取某周期全部已确认枢轴，用于构建上级 leg 窗口。"""
    rows = source.execute(
        """SELECT id, kind, pivot_time, price, locked FROM pivot
           WHERE timeframe = ? AND is_confirmed = 1 ORDER BY pivot_time, id""",
        (timeframe,),
    ).fetchall()
    points = []
    for row in rows:
        points.append({
            "id": int(row["id"]),
            "kind": row["kind"],
            "time": pd.Timestamp(row["pivot_time"]),
            "price": float(row["price"]),
            "locked": int(row["locked"] or 0),
        })

    # 与 detect._clean 一致：同类相邻只保留更极端者。
    cleaned = []
    for point in points:
        if cleaned and cleaned[-1]["kind"] == point["kind"]:
            if point["kind"] == "high":
                more_extreme = point["price"] > cleaned[-1]["price"]
            else:
                more_extreme = point["price"] < cleaned[-1]["price"]
            if more_extreme:
                cleaned[-1] = point
            continue
        cleaned.append(point)
    return cleaned


def _parent_legs(source, parent_tf):
    """返回上级 leg 列表：(局部序号, left, right, span)。"""
    points = _load_parent_pivots(source, parent_tf)
    span = common.tf_delta(parent_tf)
    return [(index + 1, points[index], points[index + 1], span)
            for index in range(len(points) - 1)]


def _aligned_parent_legs(legs, frame, parent_tf):
    """保留原始 leg 窗口用于归属判断，另造一套点对齐到本级真实极值时间。"""
    if not legs:
        return []
    points = [legs[0][1]] + [leg[2] for leg in legs]
    aligned = chart.snap_legs(points, frame, parent_tf)
    return [(leg[0], aligned[index], aligned[index + 1], leg[3])
            for index, leg in enumerate(legs)]


def _find_leg_position(legs, wave_row):
    """按 wave 时间窗口定位所属上级 leg：left.time <= start < right.time。"""
    wave_start = pd.Timestamp(wave_row["start_time"])
    for position, (_, left, right, _) in enumerate(legs):
        if left["time"] <= wave_start < right["time"]:
            return position
    wave_end = pd.Timestamp(wave_row["end_time"])
    for position, (_, left, right, span) in enumerate(legs):
        if left["time"] <= wave_end < right["time"] + span:
            return position
    return None


def _wave_pivot_points(wave_conn, source, wave_id):
    """读取 wave_pivot 对应的枢轴点序列。"""
    wave_pivots = wave_conn.execute(
        "SELECT pivot_id, seq FROM wave_pivot WHERE wave_id = ? ORDER BY seq",
        (wave_id,),
    ).fetchall()
    points = []
    for item in wave_pivots:
        row = source.execute(
            "SELECT id, kind, pivot_time, price, locked FROM pivot WHERE id = ?",
            (item["pivot_id"],),
        ).fetchone()
        if row is None:
            return None, f"枢轴 id={item['pivot_id']} 不存在"
        points.append({
            "id": int(row["id"]),
            "kind": row["kind"],
            "time": pd.Timestamp(row["pivot_time"]),
            "price": float(row["price"]),
            "locked": int(row["locked"] or 0),
        })
    return points, None


def _reconstruct_wave(wave_conn, source, wave_row, cfg, degree, aligned_pivots=None):
    """按数据库记录重建本级 wave：保留原 PolyWave / MultiWave 类型及其子浪结构。"""
    points, reason = _wave_pivot_points(wave_conn, source, wave_row["id"])
    if reason is not None:
        return None, None, reason
    if aligned_pivots:
        # 种子 wave 可能含有已升级到上级的枢轴；这些点同样要用本级真实极值时间
        points = [dict(aligned_pivots.get(point["id"], point)) for point in points]
    if len(points) < 2:
        return None, None, "wave 的枢轴点不足 2 个"
    for point in points[1:-1]:
        if point["locked"]:
            return None, None, f"内部枢轴 id={point['id']} 已锁定"
    wave_degree = int(wave_row["degree"] or degree)
    try:
        if len(points) == 2:
            left, right = points
            wave = pt.MonoWave(
                left["id"], right["id"], left["time"], right["time"],
                left["price"], right["price"], degree=wave_degree,
                start_kind=left["kind"], end_kind=right["kind"], cfg=cfg)
        elif (wave_row["structure"] or "").lower() == "multi":
            # 原结构是 MultiWave：按 wave_pivot 的一层端点定位各子浪；
            # 多腿子浪在 wave 表中有 parent_wave_id 指向本浪的记录，递归还原其内部结构。
            child_rows = wave_conn.execute(
                """SELECT id, degree, leg_count, category, pattern, signature, structure,
                          start_pivot_id, end_pivot_id, start_time, end_time,
                          parent_tf, parent_wave_id, locked
                   FROM wave WHERE parent_wave_id = ? ORDER BY id""",
                (wave_row["id"],),
            ).fetchall()
            child_map = {
                (int(child["start_pivot_id"]), int(child["end_pivot_id"])): child
                for child in child_rows
            }
            subwaves = []
            for index in range(len(points) - 1):
                start, end = points[index], points[index + 1]
                child = child_map.get((start["id"], end["id"]))
                if child is not None:
                    subwave, _, sub_reason = _reconstruct_wave(
                        wave_conn, source, child, cfg, wave_degree,
                        aligned_pivots=aligned_pivots)
                    if sub_reason is not None:
                        return None, None, f"重建 MultiWave 子浪失败: {sub_reason}"
                else:
                    subwave = pt.MonoWave(
                        start["id"], end["id"], start["time"], end["time"],
                        start["price"], end["price"], degree=wave_degree,
                        start_kind=start["kind"], end_kind=end["kind"], cfg=cfg)
                subwaves.append(subwave)
            wave = pt.MultiWave(
                subwaves, cfg, category=wave_row["category"] or "corrective",
                degree=wave_degree)
        else:
            if (len(points) - 1) % 2 == 0:
                return None, None, f" wave 点数为 {len(points)}，无法组成奇数浪"
            wave = pt.PolyWave.from_points(
                points, cfg, category=wave_row["category"] or "corrective",
                degree=wave_degree)
    except Exception as exc:  # noqa: BLE001 - 单条 wave 结构异常不应中断全量运行
        return None, None, f"重建 wave 失败: {exc}"
    return wave, points, None


def _mono_from_leg(leg, cfg, degree, start_pivot_id=None, end_pivot_id=None):
    _, left, right, _ = leg
    return pt.MonoWave(
        start_pivot_id if start_pivot_id is not None else left["id"],
        end_pivot_id if end_pivot_id is not None else right["id"],
        left["time"], right["time"], left["price"], right["price"],
        degree=degree, start_kind=left["kind"], end_kind=right["kind"], cfg=cfg)


def _compose_front(legs, index, wave, cfg, degree):
    """在原波浪前面直接增加两条上级 MonoWave leg。"""
    if index < 2:
        return None, "向前缺少两个完整上级 leg"
    category = detect.leg_category(legs, index - 2)
    if isinstance(wave, pt.MultiWave):
        first = _mono_from_leg(legs[index - 2], cfg, degree)
        second = _mono_from_leg(legs[index - 1], cfg, degree,
                                end_pivot_id=wave.start_pivot_id)
        composite = pt.MultiWave(
            [first, second, *wave.subwaves], cfg, category=category, degree=degree)
        return composite, None
    if isinstance(wave, pt.PolyWave):
        points = wave.pivots()
        first_leg = legs[index - 2]
        second_leg = legs[index - 1]
        # 前面两腿：first_leg.left -> first_leg.right(=second_leg.left) -> wave.start
        new_points = [
            {"id": first_leg[1]["id"], "time": first_leg[1]["time"],
             "price": first_leg[1]["price"], "kind": first_leg[1]["kind"]},
            {"id": second_leg[1]["id"], "time": second_leg[1]["time"],
             "price": second_leg[1]["price"], "kind": second_leg[1]["kind"]},
            *points,
        ]
        composite = pt.PolyWave.from_points(
            new_points, cfg, category=category, degree=degree)
        return composite, None
    return None, f"不支持的 wave 类型: {type(wave).__name__}"


def _compose_back(legs, index, wave, cfg, degree):
    """在原波浪后面直接增加两条上级 MonoWave leg。"""
    if index + 2 >= len(legs):
        return None, "向后缺少两个完整上级 leg"
    category = detect.leg_category(legs, index)
    if isinstance(wave, pt.MultiWave):
        second = _mono_from_leg(legs[index + 1], cfg, degree,
                                start_pivot_id=wave.end_pivot_id)
        third = _mono_from_leg(legs[index + 2], cfg, degree)
        composite = pt.MultiWave(
            [*wave.subwaves, second, third], cfg, category=category, degree=degree)
        return composite, None
    if isinstance(wave, pt.PolyWave):
        points = wave.pivots()
        first_leg = legs[index + 1]
        second_leg = legs[index + 2]
        # 后面两腿：wave.end -> first_leg.right -> second_leg.right
        new_points = [
            *points,
            {"id": first_leg[2]["id"], "time": first_leg[2]["time"],
             "price": first_leg[2]["price"], "kind": first_leg[2]["kind"]},
            {"id": second_leg[2]["id"], "time": second_leg[2]["time"],
             "price": second_leg[2]["price"], "kind": second_leg[2]["kind"]},
        ]
        composite = pt.PolyWave.from_points(
            new_points, cfg, category=category, degree=degree)
        return composite, None
    return None, f"不支持的 wave 类型: {type(wave).__name__}"


# ------------------------------------------------------------------ 组合波浪
# 连续 MonoWave 的个数：只取偶数，保证与 seed 组合后仍是奇数腿/奇数子浪
COMPOSE_SIZES = (2, 4, 6)
# 连接点扩展出的 PolyWave 浪数
JUNCTION_SIZES = (3, 5, 7)


def _pivot_sequence(source, timeframe):
    """本级已确认枢轴按时间排序的点序列（id/kind/time/price）。"""
    rows = source.execute(
        """SELECT id, kind, pivot_time, price FROM pivot
           WHERE timeframe = ? ORDER BY pivot_time""", (timeframe,)).fetchall()
    return [{"id": int(row["id"]), "kind": row["kind"],
             "time": pd.Timestamp(row["pivot_time"]),
             "price": float(row["price"])} for row in rows]


def _pivot_points(source, timeframe):
    """本级已确认枢轴 id -> {id/kind/time/price}，用于校验组合点仍属于本级周期。"""
    return {point["id"]: point for point in _pivot_sequence(source, timeframe)}


def _mono_runs(monos):
    """把首尾相接的 MonoWave 切成连续段（后一条起点 = 前一条终点）。"""
    runs = []
    for row in sorted(monos, key=lambda item: item["start_time"]):
        if runs and int(runs[-1][-1]["end_pivot_id"]) == int(row["start_pivot_id"]):
            runs[-1].append(row)
        else:
            runs.append([row])
    return runs


def _mono_wave(row, points, cfg, degree):
    """把一条 MonoWave 记录还原成对象；任一端点不在本级周期时返回 None。"""
    left = points.get(int(row["start_pivot_id"]))
    right = points.get(int(row["end_pivot_id"]))
    if left is None or right is None:
        return None
    return pt.MonoWave(left["id"], right["id"], left["time"], right["time"],
                       left["price"], right["price"], degree=degree,
                       start_kind=left["kind"], end_kind=right["kind"], cfg=cfg)


def _wave_pivot_ids(wave):
    """波浪用到的全部枢轴 id（递归到嵌套子浪）。"""
    ids = {int(point["id"]) for point in wave.pivots()}
    for sub in wave.subwaves:
        if sub.subwaves:
            ids |= _wave_pivot_ids(sub)
    return ids


def _format_pivot_path(points):
    return ", ".join(f"{int(point['id'])}:{point.get('kind', '')} "
                     f"{float(point['price']):.4f}" for point in points)


def _compose_wave(wave_conn, source, seed_row, chain, direction, points, cfg, degree):
    """把 N 条连续 MonoWave 与种子 wave 组合成一个新波浪。

    - 种子是 PolyWave：把 mono 的枢轴点拼到种子点序列两端，仍是 PolyWave；
    - 种子是 MultiWave：把这 N 条 mono 作为子浪追加进去，仍是 MultiWave；
    - 组合用到的每个点都必须仍属于本级周期（枢轴升级到上级后直接跳过）。
    """
    seed, _, reason = _reconstruct_wave(wave_conn, source, seed_row, cfg, degree)
    if seed is None:
        return None, reason
    monos = [_mono_wave(row, points, cfg, degree) for row in chain]
    if any(mono is None for mono in monos):
        return None, "组合的 MonoWave 有枢轴已不在本级周期"
    needed = _wave_pivot_ids(seed)
    for mono in monos:
        needed.update((int(mono.start_pivot_id), int(mono.end_pivot_id)))
    missing = sorted(pid for pid in needed if pid not in points)
    if missing:
        return None, f"枢轴已不在本级周期: {missing}"
    try:
        if isinstance(seed, pt.MultiWave):
            # front = 种子在前、mono 在后；back = mono 在前、种子在后
            subwaves = ([*seed.subwaves, *monos] if direction == "front"
                        else [*monos, *seed.subwaves])
            return pt.MultiWave(subwaves, cfg, category=seed.category,
                                degree=degree), None
        if isinstance(seed, pt.PolyWave):
            seed_points = [dict(point) for point in seed.pivots()]
            # 连续 mono 的点序列：首条起点 + 每条 mono 的终点
            chain_points = [{"id": int(monos[0].start_pivot_id), "time": monos[0].start_time,
                             "price": monos[0].start_price, "kind": monos[0].start_kind}]
            for mono in monos:
                chain_points.append({"id": int(mono.end_pivot_id), "time": mono.end_time,
                                     "price": mono.end_price, "kind": mono.end_kind})
            # 交界处的枢轴点只保留一份
            merged = (seed_points + chain_points[1:] if direction == "front"
                      else chain_points[:-1] + seed_points)
            return pt.PolyWave.from_points(merged, cfg, category=seed.category,
                                           degree=degree), None
    except (ValueError, TypeError) as exc:
        return None, f"组合失败: {exc}"
    return None, f"种子结构 {seed_row['structure']} 不能参与组合"


def _clear_compose(wave_conn, timeframe, start_iso, end_iso, mode=None):
    """按 --range 删除本轮范围内的组合波浪（先删后建，保证幂等）。

    默认只清 mono / junction（它们在 compose() 里重建）；mode='wave' 时只清
    wave 模式，由主流程在写入前单独调用，避免覆盖刚写入的 wave 组合。
    """
    sql = "DELETE FROM wave_compose WHERE timeframe = ?"
    args = [timeframe]
    if mode is None:
        sql += " AND compose_mode != 'wave'"
    else:
        sql += " AND compose_mode = ?"
        args.append(mode)
    if start_iso:
        sql += " AND end_time >= ?"
        args.append(start_iso)
    if end_iso:
        sql += " AND start_time < ?"
        args.append(end_iso)
    return wave_conn.execute(sql, args).rowcount


def _prune_compose(wave_conn, points, timeframe):
    """删除引用了“已不在本级周期”的枢轴的组合波浪（例如枢轴刚被升级到上级）。"""
    doomed = []
    for row in wave_conn.execute(
            "SELECT id FROM wave_compose WHERE timeframe = ? AND compose_mode != 'wave'",
            (timeframe,)):
        ids = [item["pivot_id"] for item in wave_conn.execute(
            "SELECT pivot_id FROM wave_compose_pivot WHERE compose_id = ?", (row["id"],))]
        if any(int(pid) not in points for pid in ids):
            doomed.append((row["id"],))
    if doomed:
        wave_conn.executemany("DELETE FROM wave_compose WHERE id = ?", doomed)
    return len(doomed)


def _store_compose(wave_conn, wave, metrics, child_tf, degree, seed_row, compose_n,
                   compose_dir, parent_tf, mode="mono", split_before=None,
                   category=None):
    """写入一条组合波浪及其枢轴序列。

    mode='mono'：N 条 mono + 种子 wave；mode='junction'：相邻非 mono 浪的连接枢轴
    扩展出的 PolyWave；mode='wave'：本级 wave 前后接两条上级 leg 组成的 MultiWave。
    category 省略时用 wave 自身类别；junction / wave 模式显式传入命中波型的 category（可能是 both）。
    """
    signature = wave.signature
    points = wave.pivots()
    row = wave_conn.execute(
        """SELECT id FROM wave_compose
           WHERE timeframe = ? AND signature = ? AND pattern = ? AND compose_mode = ?
             AND seed_wave_id = ? AND compose_n = ? AND compose_dir = ?""",
        (child_tf, signature, metrics["pattern"], mode, int(seed_row["id"]),
         compose_n, compose_dir)).fetchone()
    payload = (
        child_tf, degree, wave.direction, wave.leg_count, category or wave.category,
        "multi" if isinstance(wave, pt.MultiWave) else "poly",
        metrics["pattern"], float(metrics["score"] or 0.0), signature,
        int(points[0]["id"]), int(points[-1]["id"]),
        common.utc_iso(points[0]["time"]), common.utc_iso(points[-1]["time"]),
        parent_tf, int(seed_row["id"]), seed_row["rank"], compose_n, compose_dir,
        mode, split_before,
    )
    if row is None:
        cursor = wave_conn.execute(
            """INSERT INTO wave_compose
               (timeframe, degree, direction, leg_count, category, structure, pattern,
                score, signature, start_pivot_id, end_pivot_id, start_time, end_time,
                parent_tf, seed_wave_id, seed_rank, compose_n, compose_dir,
                compose_mode, split_before)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            payload)
        compose_id = cursor.lastrowid
    else:
        compose_id = row["id"]
        wave_conn.execute(
            """UPDATE wave_compose SET degree = ?, direction = ?, leg_count = ?,
                 category = ?, structure = ?, pattern = ?, score = ?,
                 start_pivot_id = ?, end_pivot_id = ?, start_time = ?, end_time = ?,
                 parent_tf = ?, seed_rank = ?, split_before = ?
               WHERE id = ?""",
            (payload[1], payload[2], payload[3], payload[4], payload[5], payload[6],
             payload[7], payload[9], payload[10], payload[11], payload[12],
             payload[13], payload[15], payload[19], compose_id))
    wave_conn.execute("DELETE FROM wave_compose_pivot WHERE compose_id = ?", (compose_id,))
    rows = []
    for index, point in enumerate(points):
        leg = wave.child_legs[index - 1] if index >= 1 else None
        rows.append((compose_id, int(point["id"]), common.utc_iso(point["time"]), index,
                     "0" if index == 0 else (leg.label if leg else ""),
                     leg.direction if leg else None))
    wave_conn.executemany(
        """INSERT INTO wave_compose_pivot
           (compose_id, pivot_id, pivot_time, seq, label, leg_direction)
           VALUES (?, ?, ?, ?, ?, ?)""", rows)
    return compose_id


def compose(wave_conn, source, child_tf, degree, parent_tf, cfg, allowed_patterns,
            threshold, start_iso=None, end_iso=None, test=False):
    """连续 MonoWave 与紧邻 wave 组合成新波浪，命中波型且得分过阈值后写入 wave_compose。

    - 只尝试 N=2/4/6；前向取紧接在种子 wave 之前的 N 条，后向取紧接在其之后的 N 条；
    - 种子只取 structure != mono、pattern 不为 fractal / mono 的顶层 wave，
      同一路径多条波型时按 signature 去重，保留名次最高的一条；
    - 组合用到的点必须仍属于本级周期（枢轴已升级到上级的波直接跳过）；
    - 每轮先剔除失效行、再按 --range 删除后重建；--test 只计算和写日志。
    """
    points = _pivot_points(source, child_tf)
    rows = [dict(row) for row in wave_conn.execute(
        """SELECT id, timeframe, degree, leg_count, category, pattern, score, rank,
                  signature, structure, start_pivot_id, end_pivot_id, start_time,
                  end_time, parent_tf, parent_wave_id
           FROM wave
           WHERE timeframe = ? AND parent_wave_id IS NULL
           ORDER BY start_time, rank""", (child_tf,))]
    monos = [row for row in rows if row["structure"] == "mono"]
    unique = {}
    for row in rows:
        if row["structure"] == "mono" or row["pattern"] in ("fractal", "mono"):
            continue
        key = row["signature"]
        if key not in unique or (row["rank"] or 99) < (unique[key]["rank"] or 99):
            unique[key] = row
    seeds = list(unique.values())
    by_end, by_start = {}, {}
    for row in seeds:
        by_end.setdefault(int(row["end_pivot_id"]), []).append(row)
        by_start.setdefault(int(row["start_pivot_id"]), []).append(row)

    runs = _mono_runs(monos)
    cleared = pruned = tested = stored = 0
    if not test:
        pruned = _prune_compose(wave_conn, points, child_tf)
        cleared = _clear_compose(wave_conn, child_tf, start_iso, end_iso)
    logger.info("%s 组合波浪：连续 mono 段 %d 个，种子 wave %d 条",
                child_tf, len(runs), len(seeds))
    for run in runs:
        for direction in ("front", "back"):
            for size in COMPOSE_SIZES:
                if len(run) < size:
                    continue
                chain = run[:size] if direction == "front" else run[-size:]
                anchor = (int(chain[0]["start_pivot_id"]) if direction == "front"
                          else int(chain[-1]["end_pivot_id"]))
                candidates = (by_end if direction == "front" else by_start).get(anchor, [])
                for seed_row in candidates:
                    tested += 1
                    wave, reason = _compose_wave(
                        wave_conn, source, seed_row, chain, direction, points, cfg, degree)
                    if wave is None:
                        logger.info("组合跳过：wave id=%s 方向=%s N=%d：%s",
                                    seed_row["id"], direction, size, reason)
                        continue
                    metrics = wave.best_pattern(allowed_patterns)
                    keep = set(pt.most_specific([item["pattern"] for item in metrics]))
                    accepted = [item for item in metrics
                                if item["pattern"] in keep
                                and float(item["score"] or 0.0) > threshold]
                    if not accepted:
                        best = max((float(item["score"] or 0.0) for item in metrics),
                                   default=0.0)
                        logger.info("组合放弃：wave id=%s 方向=%s N=%d 得分最高 %.4f "
                                    "未超过阈值 %.3f（结构=%s，腿数=%d）",
                                    seed_row["id"], direction, size, best, threshold,
                                    "multi" if isinstance(wave, pt.MultiWave) else "poly",
                                    wave.leg_count)
                        continue
                    for item in accepted:
                        logger.info("组合接受：wave id=%s 方向=%s N=%d 波型=%s 得分=%.4f "
                                    "结构=%s 腿数=%d 枢轴=%s",
                                    seed_row["id"], direction, size, item["pattern"],
                                    float(item["score"]),
                                    "multi" if isinstance(wave, pt.MultiWave) else "poly",
                                    wave.leg_count, _format_pivot_path(wave.pivots()))
                        stored += 1
                        if not test:
                            _store_compose(wave_conn, wave, item, child_tf, degree,
                                           seed_row, size, direction, parent_tf)
    if not test:
        wave_conn.commit()
    logger.info("组合波浪完成：尝试 %d 次，接受 %d 条，清理旧行 %d 条、剔除失效 %d 条%s",
                tested, stored, cleared, pruned, "（测试模式，未写库）" if test else "")
    return {"runs": len(runs), "tested": tested, "accepted": stored,
            "cleared": cleared, "pruned": pruned}


def _seed_priority(row):
    """种子去重优先级：非 fractal/mono 优先，其次名次越靠前越优先。"""
    rank = row["rank"] if row["rank"] is not None else 99
    return (row["pattern"] in ("fractal", "mono"), rank)


def compose_junction(wave_conn, source, child_tf, degree, parent_tf, cfg,
                     allowed_patterns, threshold, start_iso=None, end_iso=None,
                     test=False):
    """以相邻两条非 mono 浪（PolyWave / MultiWave）的连接枢轴为中心，扩展成 3/5/7 浪 PolyWave。

    - 只取顶层且 structure != mono 的 wave，即每个上级 leg 对应的本级 poly/multi 浪；
      同一枢轴路径多条波型时按 signature 去重，优先保留非 fractal 且名次靠前的；
    - 相邻两条首尾相接（left.end_pivot_id == right.start_pivot_id）算一个组合：
      3 条连续浪 → 2 个组合，4 条连续浪 → 3 个组合；
    - 连接点前 b 浪、后 a 浪，b + a = 3/5/7，b 取 1..floor(浪数/2)，并同时试反向 (a, b)；
    - 命中波型得分大于阈值即写入 wave_compose（compose_mode='junction'，
      category 取命中波型自己的 category，可能是 both）。
    """
    sequence = _pivot_sequence(source, child_tf)
    position = {point["id"]: index for index, point in enumerate(sequence)}
    rows = [dict(row) for row in wave_conn.execute(
        """SELECT id, structure, pattern, rank, signature, start_pivot_id, end_pivot_id,
                  start_time, end_time
           FROM wave
           WHERE timeframe = ? AND parent_wave_id IS NULL
           ORDER BY start_time, rank""", (child_tf,))]
    unique = {}
    for row in rows:
        if row["structure"] == "mono":
            continue
        current = unique.get(row["signature"])
        if current is None or _seed_priority(row) < _seed_priority(current):
            unique[row["signature"]] = row
    waves = sorted(unique.values(), key=lambda item: item["start_time"])
    # 同一段（起止枢轴相同）只留一条代表，避免同一连接点重复出组合
    spans = {}
    for row in waves:
        key = (int(row["start_pivot_id"]), int(row["end_pivot_id"]))
        current = spans.get(key)
        if current is None or _seed_priority(row) < _seed_priority(current):
            spans[key] = row
    waves = sorted(spans.values(), key=lambda item: item["start_time"])
    # 连续两条非 mono 浪算一个组合：3 条 → 2 个，4 条 → 3 个；
    # 前浪终点必须就是后浪起点，中间不允许夹着 mono 或其他浪
    pairs = [(left, right) for left, right in zip(waves, waves[1:])
             if int(left["end_pivot_id"]) == int(right["start_pivot_id"])]
    tested = stored = skipped = 0
    seen = set()
    logger.info("%s 连接点组合：非 mono 浪 %d 条，相邻组合 %d 个",
                child_tf, len(waves), len(pairs))
    for left, right in pairs:
        junction = int(left["end_pivot_id"])
        center = position.get(junction)
        if center is None:
            logger.info("连接点组合跳过：连接枢轴 %s 已不在本级周期", junction)
            skipped += 1
            continue
        for size in JUNCTION_SIZES:
            for half in range(1, size // 2 + 1):
                for legs_before, legs_after in ((half, size - half),
                                                (size - half, half)):
                    start, end = center - legs_before, center + legs_after
                    if start < 0 or end >= len(sequence):
                        continue
                    points = sequence[start:end + 1]
                    tested += 1
                    try:
                        wave = pt.PolyWave.from_points(
                            points, cfg, category="corrective", degree=degree)
                    except (ValueError, TypeError) as exc:
                        logger.info("连接点组合跳过：%d 浪（前 %d 后 %d）%s",
                                    size, legs_before, legs_after, exc)
                        skipped += 1
                        continue
                    metrics = wave.best_pattern(allowed_patterns)
                    keep = set(pt.most_specific([item["pattern"] for item in metrics]))
                    accepted = [item for item in metrics
                                if item["pattern"] in keep
                                and float(item["score"] or 0.0) > threshold]
                    if not accepted:
                        best = max((float(item["score"] or 0.0) for item in metrics),
                                   default=0.0)
                        logger.info("连接点组合放弃：连接点=%s %d 浪（前 %d 后 %d）"
                                    " 最高分 %.4f 未超过阈值 %.3f",
                                    junction, size, legs_before, legs_after, best, threshold)
                        continue
                    for item in accepted:
                        key = (wave.signature, item["pattern"])
                        if key in seen:
                            continue
                        seen.add(key)
                        category = pt.PATTERNS[item["pattern"]].category
                        logger.info("连接点组合接受：连接点=%s %d 浪（前 %d 后 %d）"
                                    " 波型=%s 得分=%.4f 类别=%s 枢轴=%s",
                                    junction, size, legs_before, legs_after,
                                    item["pattern"], float(item["score"]), category,
                                    _format_pivot_path(points))
                        stored += 1
                        if not test:
                            store_wave = pt.PolyWave.from_points(
                                points, cfg, category=category, degree=degree)
                            _store_compose(
                                wave_conn, store_wave, item, child_tf, degree, left,
                                size, "front" if legs_before < legs_after else "back",
                                parent_tf, mode="junction",
                                split_before=legs_before, category=category)
    if not test:
        wave_conn.commit()
    logger.info("连接点组合完成：尝试 %d 次，接受 %d 条，跳过 %d 次%s",
                tested, stored, skipped, "（测试模式，未写库）" if test else "")
    return {"waves": len(waves), "pairs": len(pairs), "tested": tested,
            "accepted": stored, "skipped": skipped}


def _leg_candidates(rows, parent_point_legs):
    """上级 leg 序号 -> 该 leg 下的本级顶层 wave 行（按名次排序）。"""
    mapping = {}
    for row in rows:
        position = _find_leg_position(parent_point_legs, row)
        if position is None:
            continue
        mapping.setdefault(position, []).append(row)
    return mapping


def _sub_legs(wave_obj, count, at_end):
    """取波浪最靠某一端的 count 条子 leg，返回 [(起点, 终点), ...]；不足时返回 None。"""
    points = wave_obj.pivots()
    legs = [(points[index], points[index + 1]) for index in range(len(points) - 1)]
    if len(legs) < count:
        return None
    return legs[-count:] if at_end else legs[:count]


def _core_points(legs):
    """上级 leg 的核心折线点：第 1 条 leg 的左端 + 每条 leg 的右端。"""
    return [legs[0][1]] + [leg[2] for leg in legs]


def compose_leg(wave_conn, source, parent_point_legs, child_tf, degree, parent_tf, cfg,
                allowed_patterns, threshold, start_iso=None, end_iso=None, test=False,
                aligned_parent_legs=None):
    """以上级 leg 为核心、邻居 leg 的本级子 leg 为延伸组成 3 浪 PolyWave，写入 mode='leg'。

    - 核心 1 条上级 leg：向前取前一条 leg 的本级 wave（必须非 mono）靠近核心的 2 条子 leg，
      向后取后一条 leg 开头 2 条子 leg；
    - 核心 2 条上级 leg：向前取前一条 leg 的 1 条子 leg，向后取后一条 leg 的 1 条子 leg；
    - 邻居 leg 只有 mono 波浪（或缺失/越界）时该方向跳过；
    - 拼成 3 浪 PolyWave 后评分，超过阈值写入 wave_compose；category 与核心 leg 一致，
      即用核心第一条 leg 经 detect.leg_category 判定的推动/调整类别。
    """
    composition_legs = (aligned_parent_legs if aligned_parent_legs is not None
                        else parent_point_legs)
    rows = [dict(row) for row in wave_conn.execute(
        """SELECT id, degree, structure, pattern, rank, category, leg_count, signature,
                  start_pivot_id, end_pivot_id, start_time, end_time, locked
           FROM wave
           WHERE timeframe = ? AND parent_wave_id IS NULL
           ORDER BY start_time, rank""", (child_tf,))]
    leg_waves = _leg_candidates(rows, parent_point_legs)
    cleared = 0
    if not test:
        cleared = _clear_compose(wave_conn, child_tf, start_iso, end_iso, mode="leg")
        wave_conn.commit()
    tested = stored = skipped = 0
    seen = set()
    cache = {}

    def restore(row):
        """重建单条 wave（带缓存），返回 (wave 对象, 失败原因)。"""
        key = int(row["id"])
        if key not in cache:
            aligned_pivots = {point["id"]: point for leg in composition_legs
                              for point in leg[1:3]}
            cache[key] = _reconstruct_wave(
                wave_conn, source, row, cfg, degree, aligned_pivots=aligned_pivots)
        wave_obj, _, reason = cache[key]
        return wave_obj, reason

    logger.info("%s leg 组合：上级 leg %d 条%s", child_tf, len(parent_point_legs),
                "（测试模式，未写库）" if test else f"，清理旧行 {cleared} 条")
    for core_size in (1, 2):
        for start in range(len(parent_point_legs) - core_size + 1):
            core = composition_legs[start:start + core_size]
            core_points = _core_points(core)
            # 与种子 leg 一致：用核心第一条 leg 的类别（推动/调整），1 条和 2 条核心都用它
            category = detect.leg_category(parent_point_legs, start)
            core_start = pd.Timestamp(core_points[0]["time"])
            core_end = pd.Timestamp(core_points[-1]["time"])
            if start_iso is not None and core_end < pd.Timestamp(start_iso):
                continue
            if end_iso is not None and core_start >= pd.Timestamp(end_iso):
                continue
            for direction in ("向前", "向后"):
                neighbor_pos = start - 1 if direction == "向前" else start + core_size
                if not 0 <= neighbor_pos < len(parent_point_legs):
                    continue
                options = [item for item in leg_waves.get(neighbor_pos, [])
                           if item["structure"] != "mono"]
                if not options:
                    logger.info("leg 组合跳过：上级 leg %d 只有 mono 波浪"
                                "（核心 %d leg @%d，%s）",
                                neighbor_pos, core_size, start, direction)
                    skipped += 1
                    continue
                for neighbor in options:
                    neighbor_wave, reason = restore(neighbor)
                    if reason is not None:
                        logger.info("leg 组合跳过：邻 wave id=%s %s",
                                    neighbor["id"], reason)
                        skipped += 1
                        continue
                    picked = _sub_legs(neighbor_wave, 3 - core_size,
                                       at_end=direction == "向前")
                    if picked is None:
                        logger.info("leg 组合跳过：邻 wave id=%s 子 leg 不足 %d 条",
                                    neighbor["id"], 3 - core_size)
                        skipped += 1
                        continue
                    extension = [picked[0][0]] + [pair[1] for pair in picked]
                    points = (extension[:-1] + core_points if direction == "向前"
                              else core_points + extension[1:])
                    tested += 1
                    try:
                        composite = pt.PolyWave.from_points(
                            points, cfg, category=category, degree=degree)
                    except (ValueError, TypeError) as exc:
                        logger.info("leg 组合跳过：核心 %d leg @%d %s 邻 wave id=%s：%s",
                                    core_size, start, direction, neighbor["id"], exc)
                        skipped += 1
                        continue
                    metrics = composite.best_pattern(allowed_patterns)
                    keep = set(pt.most_specific([item["pattern"] for item in metrics]))
                    accepted = [item for item in metrics
                                if item["pattern"] in keep
                                and float(item["score"] or 0.0) > threshold]
                    if not accepted:
                        best = max((float(item["score"] or 0.0) for item in metrics),
                                   default=0.0)
                        logger.info("leg 组合放弃：核心 %d leg @%d 方向=%s 邻 wave id=%s "
                                    "最高分 %.4f 未超过阈值 %.3f",
                                    core_size, start, direction, neighbor["id"],
                                    best, threshold)
                        continue
                    for item in accepted:
                        key = (composite.signature, item["pattern"])
                        if key in seen:
                            continue
                        seen.add(key)
                        logger.info("leg 组合接受：核心 %d leg @%d 方向=%s 邻 wave id=%s "
                                    "波型=%s 得分=%.4f 类别=%s 枢轴=%s",
                                    core_size, start, direction, neighbor["id"],
                                    item["pattern"], float(item["score"]), category,
                                    _format_pivot_path(points))
                        stored += 1
                        if not test:
                            _store_compose(
                                wave_conn, composite, item, child_tf, degree, neighbor,
                                core_size,
                                "front" if direction == "向前" else "back",
                                parent_tf, mode="leg", category=category)
    if not test:
        wave_conn.commit()
    logger.info("leg 组合完成：尝试 %d 次，接受 %d 条，跳过 %d 次%s",
                tested, stored, skipped, "（测试模式，未写库）" if test else "")
    return {"legs": len(parent_point_legs), "tested": tested, "accepted": stored,
            "skipped": skipped, "cleared": cleared}


def run(config_path, timeframe=None, range=None, test=False):
    config = common.load_config(config_path)
    paths = common.output_paths(config)
    common.ensure_dirs(paths)
    common.setup_logging(config, paths, logger, "wavecompose")

    cfg = config["waves"]
    pt.configure(cfg)
    pt.check_config(cfg.get("patterns", []))
    threshold = float(cfg.get("compose_threshold", 0.6))

    ordered = list(config["timeframes"])
    child_tf = timeframe or ordered[0]
    if child_tf not in ordered:
        raise ValueError(f"--timeframe 必须在 config.timeframes 中，可选 {ordered}")
    child_index = ordered.index(child_tf)
    if child_index + 1 >= len(ordered):
        raise ValueError(f"{child_tf} 没有更粗的上级周期可用于升级")
    parent_tf = ordered[child_index + 1]
    child_degree = child_index + 1
    parent_degree = child_index + 2
    allowed_patterns = list(dict.fromkeys(
        name for name in cfg.get("patterns", [])
        if name in pt.PATTERNS and name not in ("mono", "fractal")))
    if not allowed_patterns:
        raise ValueError("config.waves.patterns 没有可用的波型")

    start, end = common.parse_range(range, child_tf)
    start_iso = common.utc_iso(start) if start is not None else None
    end_iso = common.utc_iso(end) if end is not None else None
    logger.info("wavecompose 开始：本级=%s 上级=%s 阈值=%.3f 测试=%s 范围=%s ~ %s",
                child_tf, parent_tf, threshold, test,
                start_iso or "最早", end_iso or "最新")

    wave_path = paths["database"]
    source_path = common.source_database(config)
    # 用 db.connect 打开波浪库：顺带完成 structure 等列迁移，避免旧库缺列导致 SELECT 失败
    wave_conn = db.connect(wave_path)
    # 本工具只读枢轴库、只写波浪库（组合结果存 wave_compose），不再改动 pivot
    source = db.connect_source(source_path, readonly=True)
    try:
        parent_point_legs = _parent_legs(source, parent_tf)
        child_bars = chart.load_bars(config, child_tf, None, None)
        if child_bars.empty:
            raise ValueError(f"{child_tf} 没有 K 线，无法对齐上级 leg 的极值时间")
        aligned_parent_legs = _aligned_parent_legs(parent_point_legs, child_bars, parent_tf)
        aligned_parent_points = {point["id"]: point for leg in aligned_parent_legs
                                 for point in leg[1:3]}
        rows = wave_conn.execute(
            """SELECT id, timeframe, degree, leg_count, category, pattern, score, rank,
                      signature, structure, start_pivot_id, end_pivot_id, start_time, end_time,
                      parent_tf, locked
               FROM wave
               WHERE timeframe = ? AND parent_tf = ? AND parent_wave_id IS NULL
               ORDER BY start_time, score DESC, id""",
            (child_tf, parent_tf),
        ).fetchall()
        logger.info("%s 顶级 wave %d 条，上级 %s leg %d 条",
                    child_tf, len(rows), parent_tf, len(parent_point_legs))

        # wave 组合每轮重算：先按 --range 清掉旧行（仅 wave 模式），再逐条识别写入
        if not test:
            cleared_wave = _clear_compose(
                wave_conn, child_tf, start_iso, end_iso, mode="wave")
            wave_conn.commit()
            logger.info("%s wave 组合：清理旧行 %d 条", child_tf, cleared_wave)

        tested = 0
        stored = 0
        scanned = 0
        for wave_row in rows:
            wave_start = wave_row["start_time"]
            wave_end = wave_row["end_time"]
            if start_iso is not None and wave_end < start_iso:
                continue
            if end_iso is not None and wave_start >= end_iso:
                continue
            scanned += 1

            if wave_row["locked"]:
                logger.info("放弃 wave id=%s：已锁定", wave_row["id"])
                continue
            if wave_row["leg_count"] <= 1 or wave_row["pattern"] == "fractal":
                logger.info("跳过 wave id=%s：MonoWave 和 FractalWavePattern 不参与组合",
                            wave_row["id"])
                continue
            leg_pos = _find_leg_position(parent_point_legs, wave_row)
            if leg_pos is None:
                logger.info("放弃 wave id=%s：找不到所属上级 leg（start=%s）",
                            wave_row["id"], wave_row["start_time"])
                continue

            wave, _, reason = _reconstruct_wave(
                wave_conn, source, wave_row, cfg, child_degree,
                aligned_pivots=aligned_parent_points)
            if reason is not None:
                logger.info("放弃 wave id=%s：%s", wave_row["id"], reason)
                continue

            tested += 1
            # 向前、向后各自独立尝试：向前即使命中，也继续尝试向后
            attempts = []
            stored_here = 0
            for direction, builder in (("向前", _compose_front), ("向后", _compose_back)):
                composite = error = None
                try:
                    composite, error = builder(
                        aligned_parent_legs, leg_pos, wave, cfg, parent_degree)
                except Exception as exc:  # noqa: BLE001
                    error = f"{direction}组合失败: {exc}"
                if composite is None:
                    attempts.append((direction, None))
                    logger.info("wave id=%s %s未识别为波型：%s",
                                wave_row["id"], direction, error)
                    continue
                metrics = composite.best_pattern(allowed_patterns)
                keep = set(pt.most_specific([item["pattern"] for item in metrics]))
                accepted = [item for item in metrics
                            if item["pattern"] in keep
                            and float(item["score"] or 0.0) > threshold]
                attempts.append((direction, accepted[0] if accepted else None))
                if not accepted:
                    best = max((float(item["score"] or 0.0) for item in metrics),
                               default=0.0)
                    logger.info("wave id=%s %s得分最高 %.4f 未超过阈值 %.3f",
                                wave_row["id"], direction, best, threshold)
                    continue
                for item in accepted:
                    logger.info("接受 wave id=%s 方向=%s 波型=%s 得分=%.4f 类别=%s "
                                "本级波型=%s 枢轴=%s",
                                wave_row["id"], direction, item["pattern"],
                                float(item["score"]), wave_row["category"],
                                wave_row["pattern"],
                                _format_pivot_path(composite.pivots()))
                    stored_here += 1
                    stored += 1
                    if not test:
                        _store_compose(
                            wave_conn, composite, item, child_tf, child_degree,
                            wave_row, 2, "front" if direction == "向前" else "back",
                            parent_tf, mode="wave", category=wave_row["category"])
            if stored_here == 0:
                details = []
                for direction, metrics in attempts:
                    if metrics is None:
                        details.append(f"{direction}=未命中波型或未过阈值")
                    else:
                        details.append(
                            f"{direction}={metrics['pattern']} score={metrics['score']:.4f}"
                            f"(阈值 {threshold:.3f})")
                logger.info("放弃 wave id=%s：%s", wave_row["id"], "；".join(details))

        # 组合波浪：本级 mono 段 + 紧邻顶层 wave
        compose_stats = compose(
            wave_conn, source, child_tf, child_degree, parent_tf, cfg,
            allowed_patterns, threshold, start_iso, end_iso, test=test)
        # 连接点组合：相邻两条非 mono 浪的连接枢轴向前后扩展成 3/5/7 浪 PolyWave
        junction_stats = compose_junction(
            wave_conn, source, child_tf, child_degree, parent_tf, cfg,
            allowed_patterns, threshold, start_iso, end_iso, test=test)
        # leg 组合：邻接上级 leg 的子 leg 接到种子前后
        leg_stats = compose_leg(
            wave_conn, source, parent_point_legs, child_tf, child_degree, parent_tf,
            cfg, allowed_patterns, threshold, start_iso, end_iso, test=test,
            aligned_parent_legs=aligned_parent_legs)
        detail = {
            "timeframe": child_tf,
            "parent_tf": parent_tf,
            "threshold": threshold,
            "test": bool(test),
            "scanned": scanned,
            "tested": tested,
            "accepted": stored,
            "compose": compose_stats,
            "compose_junction": junction_stats,
            "compose_leg": leg_stats,
        }
        logger.info("运行完成: %s", json.dumps(detail, ensure_ascii=False))
        return detail
    except Exception as exc:
        logger.error("运行失败: %s", exc)
        logger.exception("运行失败")
        raise
    finally:
        common.close_logging(logger)
        source.close()
        wave_conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="将满足上级组合波型的本级 wave 内部枢轴升级到上级周期")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.json"),
        help="配置文件路径，默认 tools/wave/config.json")
    parser.add_argument(
        "--timeframe",
        help="本级周期，如 15m；父级取 config.timeframes 中下一个更粗周期，默认最细周期")
    parser.add_argument(
        "--range", dest="range",
        help="时间范围 start-end，如 202612180000-202612200000；"
             "时间可写 20261218 / 2026121812 / 202612181200 / 20261218120000；"
             "end 留空表示到最新；省略则不限制范围")
    parser.add_argument(
        "--test", action="store_true", default=False,
        help="测试模式：只计算并打印日志，不写数据库")

    args = parser.parse_args(argv)
    run(args.config, timeframe=args.timeframe, range=args.range, test=args.test)


if __name__ == "__main__":
    main()
