"""自定义 ZigZag 的增量落库与多周期枢轴对齐。

粗周期先计算；父级枢轴作为强制锚点先注入子周期，再由 zigzag_custom 带着锚点
继续计算，保证父级枢轴不被事后合并删除，并维护上下级分形约束。
"""

import bisect
import logging

import numpy as np
import pandas as pd

import data
import zigzag_custom

logger = logging.getLogger("zigzag.pivots")


def resolve_params(config, timeframe):
    """全局默认参数 + 该周期覆盖参数。"""
    base = dict(config["zigzag"]["default"])
    override = dict(config["zigzag"].get("timeframes", {}).get(timeframe, {}) or {})

    deviation = dict(base.get("deviation", {}))
    deviation.update(override.get("deviation", {}) or {})

    params = {**base, **{k: v for k, v in override.items() if k != "deviation"}}
    params["deviation"] = deviation
    params["depth"] = int(params.get("depth", 12))
    params["backstep"] = int(params.get("backstep", 3))
    params["leg_ratio"] = float(params.get("leg_ratio", 0.30))
    deviation.setdefault("mode", "atr")
    deviation.setdefault("value", 2)
    deviation.setdefault("atr_period", 14)

    if params["depth"] < 1 or params["backstep"] < 0:
        raise ValueError(f"{timeframe} 的 depth 必须 >=1，backstep 必须 >=0")
    if deviation["mode"] not in {"fixed", "percent", "atr"}:
        raise ValueError(f"{timeframe} 的 deviation.mode 不支持: {deviation['mode']!r}")
    return params




def _hh_ll(conn, timeframe, kind, price, pivot_time):
    row = conn.execute(
        """SELECT price FROM pivot
           WHERE timeframe = ? AND kind = ? AND pivot_time < ? AND is_confirmed = 1
           ORDER BY pivot_time DESC LIMIT 1""",
        (timeframe, kind, pivot_time),
    ).fetchone()
    if row is None:
        return None
    previous = float(row["price"])
    if kind == "high":
        return "HH" if price >= previous else "LH"
    return "LL" if price <= previous else "HL"


def locked_pivot_ids(conn):
    """返回被锁定的枢轴 id：不允许删除或改写（由波浪工具维护 pivot.locked）。"""
    rows = conn.execute("SELECT id FROM pivot WHERE locked = 1").fetchall()
    return {row[0] for row in rows}


def _locked_times(conn, timeframe):
    """某周期里被锁定波浪占用的枢轴时间。"""
    rows = conn.execute(
        "SELECT pivot_time FROM pivot WHERE timeframe = ? AND locked = 1",
        (timeframe,),
    ).fetchall()
    return {row[0] for row in rows}


def _renumber_seq(conn, timeframe):
    """按时间重排 seq（erase 重算后可能与锁定枢轴交错）。"""
    rows = conn.execute(
        "SELECT id FROM pivot WHERE timeframe = ? ORDER BY pivot_time, id", (timeframe,)
    ).fetchall()
    conn.executemany("UPDATE pivot SET seq = ? WHERE id = ?",
                     [(index, row["id"]) for index, row in enumerate(rows, start=1)])


def parent_bar_span(parent):
    """父周期单根 K 线覆盖的时间跨度，单位分钟。 如5m 返回 5 分钟。"""
    return pd.Timedelta(minutes=data.TIMEFRAME_MINUTES[parent])


def _anchor_index(child_stamps, child_index, values, stamp, span, finder):
    """把父级枢轴映射到子周期 K 线，返回其在子周期 bars 里的下标（找不到返回 None）。

    父级枢轴的时间是父级 K 线的开盘时间、价格是那根 K 线的极值，而真正产生该极值的
    往往是它内部的一根子 K 线（例如 30m 06:30 的最低点出现在 5m 06:50）。这里在父级
    K 线覆盖的子 K 线里取同向极值所在的那根，避免把父级价格强行贴到开盘那根上。
    """
    start = child_index.get(stamp)
    if start is None:
        return None
    limit = stamp + span
    end = start
    while end + 1 < len(child_stamps) and child_stamps[end + 1] < limit:
        end += 1
    window = values[start:end + 1]
    # 同价取最新一根，与主循环的 >= / <= 规则一致
    return start + len(window) - 1 - int(finder(window[::-1]))


def _prepare_anchors(conn, timeframe, bars, parent=None):
    """先注入父级枢轴，再合并锁定枢轴，返回 custom算法 计算使用的强制锚点。

    返回 (anchors, 新注入数量)。锚点先以 NULL deviation/confirm_time 落库，
    custom 扫描到该点时补齐；锁定枢轴类型或价格冲突时始终保留锁定值。
    """
    child_index = {pd.Timestamp(value): index for index, value in enumerate(bars["open_time"])}
    child_stamps = [pd.Timestamp(value) for value in bars["open_time"]]
    child_low = bars["low"].to_numpy(dtype=float)
    child_high = bars["high"].to_numpy(dtype=float)

    #被锁定的枢轴点
    locked = locked_pivot_ids(conn)

    anchors = []
    added = 0

    # 先注入父级枢轴，5m的父级枢轴是15m(同时含30m的枢轴等所有上级）。
    if parent is not None:
        span = parent_bar_span(parent) # 父周期单根 K 线覆盖的时间跨度，单位分钟。30m 返回 30 分钟

        rows = conn.execute(
            """SELECT kind, pivot_time, price, anchor_tf FROM pivot
               WHERE timeframe = ? AND is_confirmed = 1 ORDER BY pivot_time""",
            (parent,),
        ).fetchall()
        for row in rows:
            # 源头周期：父级枢轴若自己也是被注入的，继续沿用它的源头（30m->15m->5m 记 30m）
            source_tf = row["anchor_tf"] or parent
            same_side = row["kind"] == "low"
            index = _anchor_index(child_stamps, child_index, child_low if same_side else child_high,
                                  pd.Timestamp(row["pivot_time"]), span,
                                  np.argmin if same_side else np.argmax)
            if index is None:
                continue
            pivot_time = data.utc_iso(child_stamps[index])
            # 价格取子周期那根 K 线自己的极值，保证注入后的枢轴仍是该 K 线的真实极值
            price = float(child_low[index] if same_side else child_high[index])
            existing = conn.execute(
                """SELECT id, kind, price, is_confirmed FROM pivot
                   WHERE timeframe = ? AND pivot_time = ?""",
                (timeframe, pivot_time),
            ).fetchone()
            if existing is not None and existing["id"] in locked:
                if existing["kind"] != row["kind"]:
                    logger.warning("%s 在 %s 已有锁定的 %s 枢轴，与 %s 的 %s 枢轴冲突，保留锁定枢轴",
                                   timeframe, pivot_time, existing["kind"], parent, row["kind"])
                anchors.append({"index": index, "kind": existing["kind"],
                                "price": float(existing["price"]), "time": pivot_time,
                                "locked": True})
                continue
            if existing is None:
                seq = conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 AS s FROM pivot WHERE timeframe = ?",
                    (timeframe,),
                ).fetchone()["s"]
                conn.execute(
                    """INSERT INTO pivot
                       (timeframe, seq, kind, pivot_time, price, is_confirmed,
                        probability, hh_ll, prev_pivot_id, deviation, confirm_time, anchor_tf)
                       VALUES (?, ?, ?, ?, ?, 1, NULL, NULL, NULL, NULL, NULL, ?)""",
                    (timeframe, seq, row["kind"], pivot_time, price, source_tf),
                )
                added += 1
            elif (existing["kind"] != row["kind"]
                  or float(existing["price"]) != price):
                conn.execute(
                    """UPDATE pivot SET kind = ?, price = ?, is_confirmed = 1,
                           probability = NULL, deviation = NULL, confirm_time = NULL,
                           anchor_tf = ?
                       WHERE id = ?""",
                    (row["kind"], price, source_tf, existing["id"]),
                )
            else:
                conn.execute(
                    """UPDATE pivot SET is_confirmed = 1, probability = NULL, anchor_tf = ?
                       WHERE id = ?""",
                    (source_tf, existing["id"]),
                )
            anchors.append({"index": index, "kind": row["kind"],
                            "price": price, "time": pivot_time,
                            "locked": False})

    # 锁定枢轴即使不属于直接父级，也必须参与本次计算并与新枢轴连接。
    known = {anchor["time"] for anchor in anchors}
    locked_rows = conn.execute(
        """SELECT kind, pivot_time, price FROM pivot
           WHERE timeframe = ? AND is_confirmed = 1 AND locked = 1""",
        (timeframe,),
    ).fetchall()
    for row in locked_rows:
        stamp = pd.Timestamp(row["pivot_time"])
        pivot_time = data.utc_iso(stamp)
        if stamp in child_index and pivot_time not in known:
            anchors.append({"index": child_index[stamp], "kind": row["kind"],
                            "price": float(row["price"]), "time": pivot_time,
                            "locked": True})
    return sorted(anchors, key=lambda anchor: anchor["index"]), added


def sync(conn, config, timeframe, bars, seed_limit=None, parent=None):
    """计算并落库某个周期的枢轴点；parent 存在时先注入其父级锚点。

    seed_limit：只回退到该时间（含）之前的最后枢轴作为起点，用于 --erase 后重算。
    锚点缺失 deviation/confirm_time 时，自动回退到最早待处理锚点之前重算；
    被锁定波浪占用的枢轴时间一律跳过，不改写既有值。
    """
    params = resolve_params(config, timeframe)

    # 必须在注入前取增量种子，否则最新注入的父级锚点会让整段历史被跳过。
    last_row = conn.execute(
        """SELECT id, seq, kind, price, pivot_time FROM pivot
           WHERE timeframe = ? AND is_confirmed = 1
             AND (? IS NULL OR pivot_time <= ?)
           ORDER BY pivot_time DESC LIMIT 1""",
        (timeframe, seed_limit, seed_limit),
    ).fetchone()
    anchors, injected = _prepare_anchors(conn, timeframe, bars, parent=parent)

    # 有尚未被 custom 处理的父级锚点时，回退到最早锚点之前，让它真正参与计算。
    incomplete = []
    for anchor in anchors:
        if anchor["locked"]:
            continue
        row = conn.execute(
            """SELECT deviation, confirm_time FROM pivot
               WHERE timeframe = ? AND pivot_time = ?""",
            (timeframe, anchor["time"]),
        ).fetchone()
        # deviation 对序列首个枢轴可以合法为 NULL；confirm_time 才是“是否已处理”的判据。
        if row is not None and row["confirm_time"] is None:
            incomplete.append(anchor["time"])
    if incomplete:
        earliest = min(incomplete)
        if last_row is None or last_row["pivot_time"] >= earliest:
            last_row = conn.execute(
                """SELECT id, seq, kind, price, pivot_time FROM pivot
                   WHERE timeframe = ? AND is_confirmed = 1 AND pivot_time < ?
                     AND (? IS NULL OR pivot_time <= ?)
                   ORDER BY pivot_time DESC LIMIT 1""",
                (timeframe, earliest, seed_limit, seed_limit),
            ).fetchone()

    # 从数据库取最后确认枢轴作为 seed，若不在当前窗口则整窗重算。
    seed = None
    if last_row is not None:
        # 检查最后确认枢轴是否在当前窗口k线内。
        match = np.flatnonzero(bars["open_time"] == pd.Timestamp(last_row["pivot_time"]))
        if match.size:
            seed = {"kind": last_row["kind"], "price": float(last_row["price"]), "index": int(match[0])}
        else:
            logger.warning("%s 最后枢轴 %s 不在当前窗口内，回退为整窗重算", timeframe, last_row["pivot_time"])


    #调用唯一的 custom 算法；anchors 为父级与锁定枢轴约束。
    confirmed, pending, _ = zigzag_custom.compute(bars, params, seed=seed, anchors=anchors)
    if seed is not None:
        confirmed = [p for p in confirmed if p["index"] > seed["index"]]
    computed_times = {data.utc_iso(pivot["time"]) for pivot in confirmed}

    # 回退重算时删除结果里已不存在的普通枢轴；父级锚点和锁定枢轴均在计算结果中。
    window_start = data.utc_iso(bars["open_time"].iloc[0])
    window_end = data.utc_iso(bars["open_time"].iloc[-1])
    locked = locked_pivot_ids(conn)
    if seed is None:
        stale_rows = conn.execute(
            """SELECT id, pivot_time FROM pivot WHERE timeframe = ? AND is_confirmed = 1
               AND pivot_time >= ? AND pivot_time <= ?""",
            (timeframe, window_start, window_end),
        ).fetchall()
    else:
        stale_rows = conn.execute(
            """SELECT id, pivot_time FROM pivot WHERE timeframe = ? AND is_confirmed = 1
               AND pivot_time > ? AND pivot_time <= ?""",
            (timeframe, data.utc_iso(last_row["pivot_time"]), window_end),
        ).fetchall()
    stale = [row for row in stale_rows
             if row["pivot_time"] not in computed_times and row["id"] not in locked]
    for row in stale:
        conn.execute("DELETE FROM pivot WHERE id = ?", (row["id"],))

    seq = conn.execute(
        "SELECT COALESCE(MAX(seq), 0) AS s FROM pivot WHERE timeframe = ?", (timeframe,)
    ).fetchone()["s"]
    locked_times = _locked_times(conn, timeframe)
    inserted = 0
    for pivot in confirmed:
        seq += 1
        pivot_time = data.utc_iso(pivot["time"])
        if pivot_time in locked_times:
            continue
        hh_ll = _hh_ll(conn, timeframe, pivot["kind"], pivot["price"], pivot_time)
        previous = conn.execute(
            """SELECT id FROM pivot WHERE timeframe = ? AND pivot_time < ?
               AND is_confirmed = 1 ORDER BY pivot_time DESC LIMIT 1""",
            (timeframe, pivot_time),
        ).fetchone()
        conn.execute(
            """INSERT INTO pivot
               (timeframe, seq, kind, pivot_time, price, is_confirmed,
                probability, hh_ll, prev_pivot_id, deviation, confirm_time)
               VALUES (?, ?, ?, ?, ?, 1, NULL, ?, ?, ?, ?)
               ON CONFLICT (timeframe, pivot_time) DO UPDATE SET
                   kind = excluded.kind, price = excluded.price, is_confirmed = 1,
                   probability = NULL, hh_ll = excluded.hh_ll,
                   prev_pivot_id = excluded.prev_pivot_id,
                   deviation = excluded.deviation, confirm_time = excluded.confirm_time""",
            (timeframe, seq, pivot["kind"], pivot_time, pivot["price"],
             hh_ll, previous["id"] if previous else None, pivot["deviation"],
             data.utc_iso(pivot["confirm_time"])),
        )
        inserted += 1

    # 未确认枢轴：每轮先清理旧候选
    conn.execute("UPDATE kline SET is_pending = 0 WHERE timeframe = ? AND is_pending = 1",
                 (timeframe,))
    conn.execute("DELETE FROM pivot WHERE timeframe = ? AND is_confirmed = 0", (timeframe,))
    already_confirmed = False
    if pending is not None:
        pivot_time = data.utc_iso(pending["time"])
        already_confirmed = conn.execute(
            """SELECT 1 FROM pivot WHERE timeframe = ? AND pivot_time = ?
               AND is_confirmed = 1""",
            (timeframe, pivot_time),
        ).fetchone() is not None
    if pending is not None and not already_confirmed:
        seq += 1
        pivot_time = data.utc_iso(pending["time"])
        if pivot_time in locked_times:
            pending = None
        else:
            hh_ll = _hh_ll(conn, timeframe, pending["kind"], pending["price"], pivot_time)
            conn.execute(
                """INSERT INTO pivot
                   (timeframe, seq, kind, pivot_time, price, is_confirmed,
                    probability, hh_ll, prev_pivot_id, deviation, confirm_time)
                   VALUES (?, ?, ?, ?, ?, 0, ?, ?, NULL, ?, NULL)
                   ON CONFLICT (timeframe, pivot_time) DO UPDATE SET
                       price = excluded.price, probability = excluded.probability,
                       hh_ll = excluded.hh_ll, deviation = excluded.deviation""",
                (timeframe, seq, pending["kind"], pivot_time, pending["price"],
                 pending["probability"], hh_ll, pending["deviation"]),
            )

    # 最后一道交替约束只用于 seed/历史数据等边界；父级与锁定锚点永不删除。
    removed = _dedupe_alternation(conn, timeframe, {anchor["time"] for anchor in anchors})
    if not removed:
        _refresh_links(conn, timeframe)
    _renumber_seq(conn, timeframe)
    _sync_klines(conn, timeframe, bars)
    conn.commit()

    logger.info("%s 枢轴: 写入 %d 个，累计 %d 个；约束锚点 %d 个（新注入 %d），"
                "同类相邻清理 %d 个；候选 %s（概率 %s）",
                timeframe, inserted,
                conn.execute("SELECT COUNT(*) AS c FROM pivot WHERE timeframe = ? AND is_confirmed = 1",
                             (timeframe,)).fetchone()["c"],
                len(anchors), injected, removed,
                f"{pending['kind']}@{pending['time']}" if pending else "无",
                f"{pending['probability']:.2f}" if pending else "-")
    return {"inserted": inserted, "pending": pending, "injected": injected,
            "deduped": removed}


def _refresh_links(conn, timeframe):
    """按最终时间顺序刷新 prev/hh_ll/deviation；锁定枢轴本身不改写。"""
    rows = conn.execute(
        """SELECT id, kind, price FROM pivot
           WHERE timeframe = ? AND is_confirmed = 1 ORDER BY pivot_time""",
        (timeframe,),
    ).fetchall()
    locked = locked_pivot_ids(conn)
    previous = None
    last_high = last_low = None
    for row in rows:
        price = float(row["price"])
        if row["kind"] == "high":
            hh_ll = None if last_high is None else ("HH" if price >= last_high else "LH")
            last_high = price
        else:
            hh_ll = None if last_low is None else ("LL" if price <= last_low else "HL")
            last_low = price
        if row["id"] not in locked:
            deviation = None if previous is None else abs(price - float(previous["price"]))
            conn.execute(
                """UPDATE pivot SET prev_pivot_id = ?, hh_ll = ?, deviation = ?
                   WHERE id = ?""",
                (previous["id"] if previous is not None else None, hh_ll, deviation, row["id"]),
            )
        previous = row


def _sync_klines(conn, timeframe, bars):
    """只把“枢轴所在的 K 线”写入 kline 表，并用 is_pending 标注候选。

    整窗 K 线不落库：K 线本身可由 freqtrade 数据随时重建，保存全部会无谓膨胀。
    表内只保留枢轴行，因此不需要 is_pivot 标记。
    """
    pivot_rows = conn.execute(
        "SELECT id, pivot_time, is_confirmed FROM pivot WHERE timeframe = ?", (timeframe,)
    ).fetchall()
    by_time = {row["pivot_time"]: (row["id"], row["is_confirmed"]) for row in pivot_rows}

    payload = []
    for row in bars.itertuples(index=False):
        key = data.utc_iso(row.open_time)
        hit = by_time.get(key)
        if hit is None:
            continue
        is_pending = 1 if hit[1] == 0 else 0
        payload.append((timeframe, key, float(row.open), float(row.high), float(row.low),
                        float(row.close), float(row.volume or 0.0), is_pending,
                        hit[0]))
    conn.executemany(
        """INSERT INTO kline
           (timeframe, open_time, open, high, low, close, volume, is_pending, pivot_id)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (timeframe, open_time) DO UPDATE SET
               open = excluded.open, high = excluded.high, low = excluded.low,
               close = excluded.close, volume = excluded.volume,
               is_pending = excluded.is_pending,
               pivot_id = excluded.pivot_id""",
        payload,
    )
    # 枢轴被删除（外键把 pivot_id 置空）或候选失效后，对应 K 线不再需要保留：
    # 凡是没有有效枢轴引用的行都清掉
    conn.execute(
        """DELETE FROM kline WHERE timeframe = ?
           AND (pivot_id IS NULL
                OR pivot_id NOT IN (SELECT id FROM pivot WHERE timeframe = ?))""",
        (timeframe, timeframe),
    )



def _dedupe_alternation(conn, timeframe, anchor_times):
    """保证某周期的已确认枢轴严格高低交替（同类相邻时只能保留一个）。

    优先级：锁定 > 父级枢轴（anchor）> 更极端者。锁定枢轴永不删除。
    删除后重建 prev_pivot_id 链、刷新 hh_ll，并撤销被删枢轴的 kline 标记。
    返回删除的枢轴数。
    """
    locked = locked_pivot_ids(conn)
    rows = conn.execute(
        """SELECT id, kind, pivot_time, price FROM pivot
           WHERE timeframe = ? AND is_confirmed = 1 ORDER BY pivot_time""",
        (timeframe,),
    ).fetchall()
    kept, dropped = [], []
    for row in rows:
        pivot_time = data.utc_iso(row["pivot_time"])
        current = {
            "id": row["id"],
            "kind": row["kind"],
            "time": pivot_time,
            "price": float(row["price"]),
            "anchor": pivot_time in anchor_times,
            "locked": row["id"] in locked,
        }
        if not kept or kept[-1]["kind"] != current["kind"]:
            kept.append(current)
            continue

        previous = kept[-1]
        if current["locked"] or previous["locked"]:
            if current["locked"] and previous["locked"]:
                logger.warning("%s 在 %s/%s 存在同类相邻的锁定枢轴，全部保留",
                               timeframe, previous["time"], current["time"])
                kept.append(current)
            elif current["locked"]:
                dropped.append(previous)
                kept[-1] = current
            else:
                dropped.append(current)
            continue

        if current["anchor"] and not previous["anchor"]:

            dropped.append(previous)
            kept[-1] = current
            continue
        if previous["anchor"] and not current["anchor"]:
            dropped.append(current)
            continue
        if current["anchor"] and previous["anchor"]:
            logger.warning("%s 在 %s/%s 存在同类相邻的父级/锁定枢轴，全部保留",
                           timeframe, previous["time"], current["time"])
            kept.append(current)
            continue
        more_extreme = (current["price"] >= previous["price"]
                        if current["kind"] == "high"
                        else current["price"] <= previous["price"])
        if more_extreme:
            dropped.append(previous)
            kept[-1] = current
        else:
            dropped.append(current)

    if not dropped:
        return 0

    for pivot in dropped:
        conn.execute("DELETE FROM pivot WHERE id = ?", (pivot["id"],))
        conn.execute(
            """UPDATE kline SET is_pending = 0, pivot_id = NULL
               WHERE timeframe = ? AND open_time = ?""",
            (timeframe, pivot["time"]),
        )

    _refresh_links(conn, timeframe)
    return len(dropped)


def _last_confirmed_time(conn, timeframe):
    '''返回某周期的最后一个已确认枢轴时间。'''

    row = conn.execute(
        """SELECT pivot_time FROM pivot WHERE timeframe = ? AND is_confirmed = 1
           ORDER BY pivot_time DESC LIMIT 1""",
        (timeframe,),
    ).fetchone()
    return row["pivot_time"] if row else None


def _bar_start(parent_bars, stamp):
    """stamp 所属父级 K 线的开盘时间（UTC ISO）；早于窗口则返回 None。"""
    starts = [pd.Timestamp(value) for value in parent_bars["open_time"]]
    index = bisect.bisect_right(starts, stamp) - 1
    if index < 0:
        return None
    return data.utc_iso(starts[index])


def _common_pivot_pairs(conn, parent, child, parent_bars):
    """上下级共同的枢轴点对 [(父级枢轴, 子级枢轴), ...]，按父级枢轴时间降序。

    "共同"指子级枢轴落在父级枢轴那根 K 线内：父级枢轴时间是那根 K 线的开盘时间，
    极值实际由它内部的某一根子 K 线产生，两者时间一般并不相等。
    """
    starts = [pd.Timestamp(value) for value in parent_bars["open_time"]]
    if not starts:
        return []
    span = parent_bar_span(parent)
    ends = starts[1:] + [starts[-1] + span]
    pairs = []
    for row in conn.execute(
            """SELECT pivot_time FROM pivot WHERE timeframe = ? AND is_confirmed = 1""",
            (child,)):
        stamp = pd.Timestamp(row["pivot_time"])
        index = bisect.bisect_right(starts, stamp) - 1
        if index < 0 or stamp >= ends[index]:
            continue
        pairs.append((data.utc_iso(starts[index]), data.utc_iso(stamp)))
    pairs.sort(key=lambda item: item[0], reverse=True)
    return pairs


def _truncate_after(conn, timeframe, anchor_time):
    """删除 anchor 之后的非锁定枢轴（含候选），并清掉对应 K 线标记。"""
    removed = conn.execute(
        """DELETE FROM pivot WHERE timeframe = ? AND pivot_time > ? AND locked = 0""",
        (timeframe, anchor_time),
    ).rowcount
    conn.execute(
        """UPDATE kline SET is_pending = 0, pivot_id = NULL
           WHERE timeframe = ? AND open_time > ?
             AND (pivot_id IS NULL OR pivot_id NOT IN (
                   SELECT id FROM pivot WHERE locked = 1))""",
        (timeframe, anchor_time),
    )
    return removed


def erase(conn, timeframes, bars):
    """清掉对齐起点之后的非锁定枢轴，供重新计算。

    起点取所选周期 K 线窗口起点的最晚值，保证所有周期都覆盖重算区间。
    锁定枢轴保留：重算出的新枢轴与它们共存。
    返回清理起点（UTC ISO），作为 sync 的 seed 上限。
    """
    anchor = max(pd.Timestamp(bars[tf]["open_time"].iloc[0]) for tf in timeframes)
    anchor_iso = data.utc_iso(anchor)
    locked = locked_pivot_ids(conn)
    placeholders = ", ".join("?" for _ in locked)
    removed = 0
    for timeframe in timeframes:
        sql = "DELETE FROM pivot WHERE timeframe = ? AND pivot_time >= ?"
        params = [timeframe, anchor_iso]
        if locked:
            sql += f" AND id NOT IN ({placeholders})"
            params.extend(sorted(locked))
        removed += conn.execute(sql, params).rowcount
    conn.commit()
    logger.info("erase: 从 %s 起清理 %d 个非锁定枢轴（保留 %d 个锁定枢轴）",
                anchor_iso, removed, len(locked))
    return anchor_iso


def build_alignment(conn, config, timeframes, bars):
    """按"最后一个枢轴点"对齐上下级，返回父子链 [(parent, child), ...]（粗->细）。

    对每一对 parent=上级、child=下级：
    - 上级最后枢轴早于下级：以双方最后一个共同枢轴（通常就是上级最后枢轴）为起点，
      截断下级其后的枢轴，由后续 sync 从该点重算下级；
    - 上级最后枢轴晚于下级：上级回退到双方最后一个共同枢轴，从该点重算上级；
    - 没有共同枢轴、或重算起点不在该级 K 线窗口内（取数范围不足）：无法对齐，
      跳过中间周期，改由上级与更细的周期按同样规则对齐。

    截断发生在 pivots.sync 之前，sync 会以截断后的最后枢轴为 seed 增量续算。
    """
    from data import TIMEFRAME_MINUTES

    # 按时间降序（粗->细）
    ordered = sorted(timeframes, key=lambda tf: TIMEFRAME_MINUTES[tf])

    pairs = []
    parent_idx = len(ordered) - 1
    child_idx = parent_idx - 1
    while child_idx >= 0:
        parent, child = ordered[parent_idx], ordered[child_idx]
        parent_last = _last_confirmed_time(conn, parent)
        child_last = _last_confirmed_time(conn, child)

        # 有一方还没算过：无需对齐，各自整窗计算，后续 nesting 保证父级枢轴注入子级
        if parent_last is None or child_last is None:
            pairs.append((parent, child))

            #循环 跳过更细周期，继续对齐更粗周期
            parent_idx = child_idx
            child_idx -= 1
            continue

        # 子级最后枢轴落在父级最后枢轴那根 K 线内即视为已对齐
        if _bar_start(bars[parent], pd.Timestamp(child_last)) == parent_last:
            logger.info("%s 与 %s 最后枢轴已对齐（%s），无需重算", parent, child, parent_last)
            pairs.append((parent, child))
            parent_idx = child_idx
            child_idx -= 1
            continue

        # 找到上下周期的共同枢轴点，尝试对齐
        commons = _common_pivot_pairs(conn, parent, child, bars[parent])
        if not commons:
            logger.warning("%s 与 %s 没有共同枢轴点，无法对齐，尝试与更细周期对齐",
                           parent, child)
            child_idx -= 1
            continue

        anchor_parent, anchor_child = commons[0]  #对齐的枢轴点
        target = child if parent_last < child_last else parent
        anchor = anchor_child if target == child else anchor_parent
        if not bool((bars[target]["open_time"] == pd.Timestamp(anchor)).any()):
            logger.warning("%s 与 %s 的对齐起点 %s 不在 %s 的 K 线窗口内（取数不足），"
                           "无法对齐，尝试与更细周期对齐",
                           parent, child, anchor, target)
            child_idx -= 1
            continue

        # 截断下级其后的枢轴，由后续 sync 从该点重算下级
        removed = _truncate_after(conn, target, anchor)
        logger.info("对齐: %s 最后枢轴 %s / %s 最后枢轴 %s -> 回退到共同枢轴，对齐的目标周期:%s ( %s ) 重算"
                    "（删除其后 %d 个枢轴）",
                    parent, parent_last, child, child_last, target, anchor, removed)
        pairs.append((parent, child))
        parent_idx = child_idx
        child_idx -= 1

    conn.commit()
    return pairs
