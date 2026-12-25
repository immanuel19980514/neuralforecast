"""自定义 ZigZag 的增量落库与多周期枢轴对齐。

粗周期先计算；父级枢轴作为强制锚点先注入子周期，再由 zigzag_custom 带着锚点
继续计算，保证父级枢轴不被事后合并删除，并维护上下级分形约束。
"""

import logging

import numpy as np
import pandas as pd

import data
import zigzag_custom

logger = logging.getLogger("zigzag.pivots")


def resolve_params(config, timeframe, update=1):
    """按 --update 选第 N 组默认参数（1 起，超出取最后一组）；deviation 各周期共用。"""
    section = config["zigzag"]["default"]
    presets = list(section.get("update") or [])
    if presets:
        index = min(max(int(update), 1), len(presets)) - 1
        params = dict(presets[index])
    else:
        params = {k: v for k, v in section.items() if k not in ("update", "deviation")}

    deviation = dict(section.get("deviation", {}))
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


def _prepare_anchors(conn, timeframe, bars, parent=None, update=1):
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
                conn.execute(
                    """INSERT INTO pivot
                       (timeframe, kind, pivot_time, price, is_confirmed,
                        probability, hh_ll, prev_pivot_id, deviation, confirm_time, anchor_tf, "update")
                       VALUES (?, ?, ?, ?, 1, NULL, NULL, NULL, NULL, NULL, ?, ?)""",
                    (timeframe, row["kind"], pivot_time, price, source_tf, int(update)),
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


def _record_candidate(conn, timeframe, pending):
    """记录本轮未确认候选，并回填上一条候选的最终结果（只记录，不改变识别行为）。

    - 上一条候选在本轮被确认为枢轴 → outcome='confirmed'；
    - 上一条候选已消失（换了方向或换了位置）→ outcome='rejected'；
    - 与本轮完全相同的候选 → 继续保持 pending，只刷新快照时间与特征。
    """
    as_of = data.utc_iso(pd.Timestamp.now(tz="UTC"))
    current = None
    if pending is not None:
        current = (pending["kind"], data.utc_iso(pending["time"]))

    # 最终确认结果以数据库为准：可能已在本轮的交替清理里被删掉
    confirmed = {
        (row["kind"], row["pivot_time"]): row
        for row in conn.execute(
            """SELECT id, kind, pivot_time, confirm_time FROM pivot
               WHERE timeframe = ? AND is_confirmed = 1""", (timeframe,))
    }
    rows = conn.execute(
        """SELECT id, kind, pivot_time FROM pivot_candidate
           WHERE timeframe = ? AND outcome = 'pending'""", (timeframe,)).fetchall()
    for row in rows:
        key = (row["kind"], row["pivot_time"])
        if key == current:
            continue
        hit = confirmed.get(key)
        if hit is not None:
            conn.execute(
                """UPDATE pivot_candidate
                   SET outcome = 'confirmed', outcome_pivot_id = ?,
                       outcome_confirm_time = ? WHERE id = ?""",
                (int(hit["id"]), hit["confirm_time"], row["id"]))
        else:
            conn.execute(
                "UPDATE pivot_candidate SET outcome = 'rejected' WHERE id = ?", (row["id"],))

    if pending is None:
        return
    pivot_time = data.utc_iso(pending["time"])
    previous = conn.execute(
        """SELECT id FROM pivot WHERE timeframe = ? AND pivot_time < ?
           AND is_confirmed = 1 ORDER BY pivot_time DESC LIMIT 1""",
        (timeframe, pivot_time)).fetchone()
    conn.execute(
        """INSERT INTO pivot_candidate
           (timeframe, as_of, kind, pivot_time, price, last_pivot_id, bars_since,
            need, rev_ratio, age_ratio, ext_ratio, probability)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT (timeframe, kind, pivot_time) DO UPDATE SET
               as_of = excluded.as_of, price = excluded.price,
               last_pivot_id = excluded.last_pivot_id, bars_since = excluded.bars_since,
               need = excluded.need, rev_ratio = excluded.rev_ratio,
               age_ratio = excluded.age_ratio, ext_ratio = excluded.ext_ratio,
               probability = excluded.probability,
               outcome = 'pending', outcome_pivot_id = NULL, outcome_confirm_time = NULL""",
        (timeframe, as_of, pending["kind"], pivot_time, pending["price"],
         previous["id"] if previous else None, pending.get("bars_since"),
         pending.get("need"), pending.get("rev_ratio"), pending.get("age_ratio"),
         pending.get("ext_ratio"), pending["probability"]))


def sync(conn, config, timeframe, bars, seed_limit=None, parent=None, update=1):
    """整窗重算并落库某个周期的枢轴点；parent 存在时先注入其父级锚点。

    从现有 K 线窗口起点全量计算，不再沿用最后枢轴增量续算；
    已有枢轴按 (timeframe, pivot_time) 保留并更新信息，不存在则新增，
    新增记录把 update 写入 pivot."update"。
    被锁定波浪占用的枢轴时间一律跳过，不改写既有值。
    """
    params = resolve_params(config, timeframe, update)
    window_start = data.utc_iso(bars["open_time"].iloc[0])
    window_end = data.utc_iso(bars["open_time"].iloc[-1])
    # 在注入锚点和整窗重算前记录窗口内已有枢轴，用于区分“已有并更新”和“本次新插入”。
    existing_before = {
        row["pivot_time"] for row in conn.execute(
            """SELECT pivot_time FROM pivot
               WHERE timeframe = ? AND is_confirmed = 1
                 AND pivot_time >= ? AND pivot_time <= ?""",
            (timeframe, window_start, window_end),
        )
    }
    anchors, injected = _prepare_anchors(conn, timeframe, bars, parent=parent, update=update)

    # 调用唯一的 custom 算法；anchors 为父级与锁定枢轴约束。
    confirmed, pending, _ = zigzag_custom.compute(bars, params, seed=None, anchors=anchors)
    computed_times = {data.utc_iso(pivot["time"]) for pivot in confirmed}

    # 删除结果里已不存在的普通枢轴；父级锚点和锁定枢轴均在计算结果中。
    locked = locked_pivot_ids(conn)
    stale_rows = conn.execute(
        """SELECT id, pivot_time FROM pivot WHERE timeframe = ? AND is_confirmed = 1
           AND pivot_time >= ? AND pivot_time <= ?""",
        (timeframe, window_start, window_end),
    ).fetchall()
    stale = [row for row in stale_rows
             if row["pivot_time"] not in computed_times and row["id"] not in locked]
    for row in stale:
        conn.execute("DELETE FROM pivot WHERE id = ?", (row["id"],))

    locked_times = _locked_times(conn, timeframe)
    inserted = 0
    updated = 0
    for pivot in confirmed:
        pivot_time = data.utc_iso(pivot["time"])
        if pivot_time in locked_times:
            continue
        if pivot_time in existing_before:
            updated += 1
        else:
            inserted += 1
        hh_ll = _hh_ll(conn, timeframe, pivot["kind"], pivot["price"], pivot_time)
        previous = conn.execute(
            """SELECT id FROM pivot WHERE timeframe = ? AND pivot_time < ?
               AND is_confirmed = 1 ORDER BY pivot_time DESC LIMIT 1""",
            (timeframe, pivot_time),
        ).fetchone()
        conn.execute(
            """INSERT INTO pivot
               (timeframe, kind, pivot_time, price, is_confirmed,
                probability, hh_ll, prev_pivot_id, deviation, confirm_time, "update")
               VALUES (?, ?, ?, ?, 1, NULL, ?, ?, ?, ?, ?)
               ON CONFLICT (timeframe, pivot_time) DO UPDATE SET
                   kind = excluded.kind, price = excluded.price, is_confirmed = 1,
                   probability = NULL, hh_ll = excluded.hh_ll,
                   prev_pivot_id = excluded.prev_pivot_id,
                   deviation = excluded.deviation, confirm_time = excluded.confirm_time""",
            (timeframe, pivot["kind"], pivot_time, pivot["price"],
             hh_ll, previous["id"] if previous else None, pivot["deviation"],
             data.utc_iso(pivot["confirm_time"]), int(update)),
        )
        # 计数已在循环开头按运行前快照判定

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
        pivot_time = data.utc_iso(pending["time"])
        if pivot_time in locked_times:
            pending = None
        else:
            hh_ll = _hh_ll(conn, timeframe, pending["kind"], pending["price"], pivot_time)
            conn.execute(
                """INSERT INTO pivot
                   (timeframe, kind, pivot_time, price, is_confirmed,
                    probability, hh_ll, prev_pivot_id, deviation, confirm_time, "update")
                   VALUES (?, ?, ?, ?, 0, ?, ?, NULL, ?, NULL, ?)
                   ON CONFLICT (timeframe, pivot_time) DO UPDATE SET
                       price = excluded.price, probability = excluded.probability,
                       hh_ll = excluded.hh_ll, deviation = excluded.deviation""",
                (timeframe, pending["kind"], pivot_time, pending["price"],
                 pending["probability"], hh_ll, pending["deviation"], int(update)),
            )

    # 最后一道交替约束只用于 seed/历史数据等边界；父级与锁定锚点永不删除。
    removed = _dedupe_alternation(conn, timeframe, {anchor["time"] for anchor in anchors})
    if not removed:
        _refresh_links(conn, timeframe)
    _sync_klines(conn, timeframe, bars)
    _record_candidate(conn, timeframe, pending)
    conn.commit()

    logger.info("%s 枢轴: 数据库已有并更新 %d 个，新插入 %d 个，累计 %d 个；"
                "约束锚点 %d 个（新注入 %d），同类相邻清理 %d 个；候选 %s（概率 %s）",
                timeframe, updated, inserted,
                conn.execute(
                    "SELECT COUNT(*) AS c FROM pivot WHERE timeframe = ? AND is_confirmed = 1",
                    (timeframe,)).fetchone()["c"],
                len(anchors), injected, removed,
                f"{pending['kind']}@{pending['time']}" if pending else "无",
                f"{pending['probability']:.2f}" if pending else "-")
    return {"inserted": inserted, "updated": updated, "pending": pending,
            "injected": injected, "deduped": removed}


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
