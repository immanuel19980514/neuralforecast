"""自定义非重绘 ZigZag：双极值跟踪 + 波段确认。

规则：
1. 只使用已经收盘的 K 线（由 data.py 保证）。
2. 跟踪自上一枢轴以来的最高价 hi 与最低价 lo：上一枢轴为 high 时候选为 lo，
   为 low 时候选为 hi。当波段幅度（hi_price - lo_price，即从上一枢轴/同向极值到
   反向候选极值的距离）达到要求阈值，且候选极值已过去至少 backstep 根 K 线时，
   该反向候选才被“确认”为枢轴点。确认只依赖已收盘 K 线，普通枢轴确认后不再修改。
   确认时会把枢轴价格/位置回看到“上一枢轴之后”整段 K 线里真正的极值点：
   depth 只影响确认时机与阈值，不会让枢轴停在中途被丢弃的次极值上。
3. Depth   ：期望的相邻枢轴间距（软约束，不是硬性最小间隔）。用当前 K 线到上一
   枢轴的已走 K 线数 spacing = i - last["index"] 计算 rate = spacing / depth，
   决定确认阈值（阈值随当前 K 线推进而降低）：
   - rate < 1      ：在 n 倍 ATR 标准阈值与 max(leg_ratio×上一段 leg 高度, 2×标准阈值)
                     之间线性插值（越靠近上一枢轴要求越大，且阈值不低于 2×标准阈值）；
   - 1 <= rate < 2 ：阈值保持 n 倍 ATR 标准阈值；
   - 2 <= rate < 3 ：阈值从 n 倍 ATR 线性收缩到 0；
   - rate >= 3     ：强制确认（仍须满足 backstep）。
   价格突破上一枢轴时，跳过阈值与 backstep，直接把上一枢轴之后的反向极值确认为枢轴；
   父级/锁定锚点强制落点，并可能回撤同类的普通枢轴。
   depth选5，4，3；=5时80%，60，40，20，0  =4时75，50，25，0；等于3时66.7，33.3，0
4. Backstep：候选极值所在 K 线到确认 K 线至少要间隔的 K 线数（不是“达到阈值后再额外等
   backstep 根”；与阈值条件同时判断，谁后满足以谁为准）。设为 0 可关闭该等待。
   backstep选3，2，1；
5. Deviation：固定数值 fixed / 百分比 percent / n 倍 ATR 三种模式。
"""

import logging

import numpy as np
import pandas as pd

import data

logger = logging.getLogger("zigzag.custom")


def atr_series(bars, period):
    """Wilder ATR（只用已收盘 K 线，因果计算）。"""
    period = max(int(period), 1)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    prev_close = np.concatenate(([close[0]], close[:-1]))
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
    tr[0] = high[0] - low[0]
    return pd.Series(tr).ewm(alpha=1.0 / period, adjust=False, min_periods=1).mean().to_numpy()


def threshold(params, atr_value, ref_price):
    '''计算当前极值的确认阈值，返回实际价格相差的数值。'''

    deviation = params["deviation"]
    mode, value = deviation["mode"], float(deviation["value"])
    if mode == "fixed":
        return max(value, 1e-12)
    if mode == "percent":
        return max(abs(ref_price) * value / 100.0, 1e-12)

    #atr * n 倍 ATR
    return max(value * float(atr_value), 1e-12)


def _required_reversal(params, atr_value, ref_price, spacing, leg_height):
    """按“当前 K 线到上一枢轴的已走 K 线数 / depth”给出当前确认所需的波段幅度。

    返回实际价格相差的数值；返回 None 表示强制确认。

    need = threshold(params, atr_value, ref_price) 为标准阈值，
    rate = spacing / depth：
    - rate < 1      ：在 need 与 max(leg_ratio×上一段 leg 高度, 2×need) 之间线性插值，
                      越靠近上一枢轴要求越高；
    - 1 <= rate < 2 ：阈值保持为 need；
    - 2 <= rate < 3 ：阈值为 (3 - rate) × need，随间距增大线性收缩到 0；
    - rate >= 3     ：返回 None，强制确认（调用方仍需检查 backstep）。
    """

    #need 是当前极值的确认阈值 = n * ATR 标准阈值
    need = threshold(params, atr_value, ref_price)
    depth = max(int(params["depth"]), 1)
    rate = max(spacing, 0) / depth
    if rate >= 3.0:
        return None
    if rate >= 2.0:
        return (3.0 - rate) * need
    if rate >= 1.0:
        return need

    # rate < 1.0：越靠近上一枢轴要求越高，但不得低于 need
    leg_ratio = float(params.get("leg_ratio", 0.30))
    #base 是 30% * leg_height 或 2 * need 中较大的一个
    base = max(leg_ratio * float(leg_height or 0.0), 2 * need) #rate<1 时要求恒 ≥ 2*need

    # 1.0-rate，就是走了20%，就取80% * 
    return need + (base - need) * (1.0 - rate)


def compute(bars, params, seed=None, anchors=None):
    """
    计算这个周期的 bars 上 ZigZag，返回 (confirmed, pending, atr)。

    Args:
        bars: 该周期的 K 线 DataFrame，需含 open_time/high/low/close 列，按时间升序，
            且只包含已收盘的 K 线；确认与阈值都只依赖这些行。
        params: 该周期的参数字典，使用 depth/backstep/deviation，
            deviation 内含 mode（fixed/percent/atr）、value、atr_period。 默认是 atr）、value * ATR(atr_period)。
        seed: 数据库里最后一个已确认枢轴，字段 index/kind/price；
            为空表示整窗重算，
            非空时从 seed.index + 1 接着扫描，seed 不在窗口内则回退为整窗重算。
        anchors: 必须保留的父级/锁定枢轴列表，字段 index/kind/price/time。
            扫描到锚点时强制确认、更新 deviation/confirm_time，并从该点重置极值跟踪；
            若锚点与刚算出的普通枢轴同类，先回补上一枢轴到锚点之间已成立的反向候选，
            再回撤普通枢轴，锚点本身永不删除。

    Returns:
        confirmed: 已确认枢轴列表，按时间升序，每项含 kind（high/low）、price、index、
            time、confirm_time、deviation（与上一枢轴的价格差），锚点额外带 anchor=True。
        pending: 末尾仍未确认的候选枢轴；含 kind/price/index/time/probability/
            deviation/bars_since，无枢轴或窗口为空时为 None。
        atr: 与 bars 等长的 Wilder ATR 数组，bars 为空时为空数组。
    """
    bars_length = len(bars)
    if bars_length == 0:
        return [], None, np.array([])

    #1.取数 ：从dataframe的bars中提取`high/low/times` 数组 
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    times = bars["open_time"].to_numpy()
    #Wilder ATR 序列（只用已收盘 K 线，因果）。
    atr = atr_series(bars, params["deviation"]["atr_period"])

    #depth 和上一个枢轴点的最合适距离，划分（0-depth-2depth-*），密度控制
    #`depth` ：枢轴间距下限 。相邻两个确认枢轴至少要隔`depth` 根 K 线，压掉小锯齿。`depth` 越大，识别出的波段越粗、枢轴越少。5m/15m 配 6、30m 配 10，是为了让子周期枢轴密度约为父浪 leg 的 3 倍，父 leg 内才有足够子枢轴分形。
    #backstep 理论上的多少根k线后，和阈值一起确认枢轴点。实际中，根据数据情况调整。
    #`backstep` ：确认等待期 。极值出现后必须再经过`backstep` 根已收盘 K 线才允许确认，避免刚冒出的尖刺被立刻写成枢轴。它同时决定`confirm_time ≥ pivot_time + backstep` ，这是 non-repainting 的时间证据。
    #两者不可互相替代：`depth` 约束“两个枢轴之间隔多远”，`backstep` 约束“极值出现后等多久才确认”；真正的幅度门槛由`deviation` （fixed / percent / n×ATR）决定。所以实际确认条件是“间距 + 等待 + 反转幅度”三者同时满足。
    depth, backstep = params["depth"], params["backstep"]
    anchor_map = { #上级数轴点形成的锚点
        int(anchor["index"]): anchor
        for anchor in (anchors or [])
        if 0 <= int(anchor["index"]) < bars_length
    }

    #2.接续 ：若数据库有最后确认枢轴，用其`kind/price/index` 作 seed，从`seed.index + 1` 开始扫描；
    last = None
    seed_last = None

    if seed is not None: #数据库有最后确认枢轴
        last = {"kind": seed["kind"], "price": float(seed["price"]),  "index": int(seed["index"]),  "anchor": int(seed["index"]) in anchor_map}
        seed_last = last
    start = last["index"] + 1 if last is not None else 0
    #seed 不在当前窗口则整窗重算。
    if start >= bars_length:
        return [], None, atr

    hi_price, hi_index = high[start], start
    lo_price, lo_index = low[start], start
    confirmed = [] # 已确认枢轴列表

    #3.跟踪候选极值 ：每根 K 线更新`hi_price/hi_index` 与`lo_price/lo_index` （用`>=` /`<=` ，同价取最新）。
    for i in range(start, bars_length):
        anchor = anchor_map.get(i)
        if anchor is not None:
            # 锚点与上一枢轴同类时，中间那段往返往往还没走满 backstep 就被打断。
            # 父级枢轴本身已证明这段往返成立，先按阈值回补反向候选，
            # 否则下面的回撤会把刚算出的普通枢轴一起吞掉，丢掉一根真实的浪。
            if last is not None and last["kind"] == anchor["kind"]:
                if last["kind"] == "high":
                    kind = "low"
                    index = _leg_extreme(low, last["index"], i, find_max=False)
                    price, reversal = float(low[index]), hi_price - float(low[index])
                else:
                    kind = "high"
                    index = _leg_extreme(high, last["index"], i, find_max=True)
                    price, reversal = float(high[index]), float(high[index]) - lo_price

                required = _required_reversal(params, atr[i], price,
                                              i - last["index"], last.get("deviation"))
                if (last["index"] < index < i
                        and (required is None or reversal >= required)):
                    confirmed.append(_pivot(kind, price, index, times, i, last))
                    last = confirmed[-1]

            # 父级/锁定枢轴强制落点。若与刚算出的普通枢轴同类，只回撤普通枢轴；
            # 上一个点是 seed 或锚点时不在算法内删除，交由落库后的保护规则处理。
            if (last is not None and last["kind"] == anchor["kind"] and confirmed
                    and not last.get("anchor", False)):
                confirmed.pop() #只回撤上一个已经确认的普通枢轴
                last = confirmed[-1] if confirmed else seed_last
            pivot = _pivot(anchor["kind"], float(anchor["price"]), i, times, i, last)
            pivot["anchor"] = True
            confirmed.append(pivot) #加入锚点
            last = pivot
            hi_price, hi_index = high[i], i
            lo_price, lo_index = low[i], i
            continue
        #end of anchor 存在

        if high[i] >= hi_price: #新高
            hi_price, hi_index = high[i], i
        if low[i] <= lo_price: #新低
            lo_price, lo_index = low[i], i

        #a.尚无枢轴 ：满足“高点 − 当前最低 ≥ 阈值”且“高点已过`backstep` 根”才确认，首个枢轴固定为`high` 。
        if last is None:
            # 首个枢轴为空时，直接确认新高，因为规则是默认high起步
            required = _required_reversal(params, atr[i], hi_price, i - hi_index, None)
            ready = ((required is None or hi_price - low[i] >= required)
                     and i - hi_index >= backstep)
            if ready:
                confirmed.append(_pivot("high", hi_price, hi_index, times, i, None))
                last = confirmed[-1]
                hi_price, hi_index, lo_price, lo_index = _reset_extremes(high, low, last, i)
            continue

        if last["kind"] == "high": #last是上一个confirmed的数轴点
            required = _required_reversal(params, atr[i], lo_price,
                                          i - last["index"], last.get("deviation"))
            reversal = hi_price - lo_price #当前高点到当前低点的回撤
            # 价格突破前高：当前未确认的低点候选必须先落地。已确认枢轴不可重绘、
            # 交替规则又不允许两个连续 high，若不先确认这个低点，后续新的高点
            # 会把真实回调低点连同它之后的浪一起吞掉。这里不看阈值/backstep，
            # 直接取 (last, i] 区间的真实极值确认，confirm_time 取突破这根 K 线。
            if high[i] > last["price"]:
                index = _leg_extreme(low, last["index"], i, find_max=False)
                if index > last["index"]:
                    confirmed.append(_pivot("low", float(low[index]), index, times, i, last))
                    last = confirmed[-1]
                    hi_price, hi_index, lo_price, lo_index = _reset_extremes(high, low, last, i)
                    continue
            ready = (required is None or reversal >= required) and i - lo_index >= backstep
            if ready:
                # 确认时才回看整段：depth 过滤/重置可能丢掉中途的更低价，这里还原真正的 low
                index = _leg_extreme(low, last["index"], i, find_max=False)
                confirmed.append(_pivot("low", float(low[index]), index, times, i, last))
                last = confirmed[-1]
                hi_price, hi_index, lo_price, lo_index = _reset_extremes(high, low, last, i)
        else: #last["kind"] == "low":
            required = _required_reversal(params, atr[i], hi_price,
                                          i - last["index"], last.get("deviation"))
            reversal = hi_price - lo_price
            # 价格突破前低：当前未确认的高点候选必须先落地。已确认枢轴不可重绘、
            # 交替规则又不允许两个连续 low，若不先确认这个高点，后续新的低点
            # 会把真实反弹高点连同它之后的浪一起吞掉。这里不看阈值/backstep，
            # 直接取 (last, i] 区间的真实极值确认，confirm_time 取突破这根 K 线。
            if low[i] < last["price"]:
                index = _leg_extreme(high, last["index"], i, find_max=True)
                if index > last["index"]:
                    confirmed.append(_pivot("high", float(high[index]), index, times, i, last))
                    last = confirmed[-1]
                    hi_price, hi_index, lo_price, lo_index = _reset_extremes(high, low, last, i)
                    continue
            ready = (required is None or reversal >= required) and i - hi_index >= backstep
            if ready:
                # 确认时才回看整段：depth 过滤/重置可能丢掉中途的更高价，这里还原真正的 high
                index = _leg_extreme(high, last["index"], i, find_max=True)
                confirmed.append(_pivot("high", float(high[index]), index, times, i, last))
                last = confirmed[-1]
                hi_price, hi_index, lo_price, lo_index = _reset_extremes(high, low, last, i)

    pending = _pending(hi_price, hi_index, lo_price, lo_index, last, params, atr, bars_length, times, depth)

    logger.info("custom 算法计算结果: bars=%d(%s ~ %s) confirmed=%d pending=%s atr=%d根 末值=%.8f",
                bars_length, data.utc_iso(times[0]), data.utc_iso(times[-1]),
                len(confirmed), pending, len(atr),
                float(atr[-1]) if len(atr) else float("nan"))
    logger.debug("custom confirmed=%s", confirmed)

    return confirmed, pending, atr


def _leg_extreme(values, start, end, find_max):
    """返回 (start, end] 区间内极值的下标；同价取最新一根，与主循环的 >= / <= 规则一致。"""
    window = values[start + 1:end + 1]
    if window.size == 0:
        return end
    offset = len(window) - 1 - int((np.argmax(window[::-1]) if find_max
                                    else np.argmin(window[::-1])))
    return start + 1 + offset


def _reset_extremes(high, low, pivot, confirm_index):
    """确认枢轴后重置双极值跟踪，返回 (hi_price, hi_index, lo_price, lo_index)。

    与枢轴同向的极值直接锚定在枢轴本身（它已是该方向的最大/最小值）；
    反向候选取 (枢轴, 确认 K 线] 区间的真实极值——确认往往滞后若干根 K 线，
    若像旧实现那样只从确认那根重新起算，就会丢掉确认前已经出现的更低/更高点，
    导致枢轴价格不是该段真正的极值。
    """
    index = int(pivot["index"])
    if confirm_index <= index:
        return float(high[confirm_index]), confirm_index, float(low[confirm_index]), confirm_index

    window_high = high[index + 1:confirm_index + 1]
    window_low = low[index + 1:confirm_index + 1]
    if pivot["kind"] == "high":
        # 反转取最小 low；同价取最新一根（与主循环的 <= 规则一致）
        offset = len(window_low) - 1 - int(np.argmin(window_low[::-1]))
        return (float(pivot["price"]), index,
                float(window_low[offset]), index + 1 + offset)

    #if pivot["kind"] == "low":
    offset = len(window_high) - 1 - int(np.argmax(window_high[::-1]))
    return (float(window_high[offset]), index + 1 + offset,
            float(pivot["price"]), index)


def _pivot(kind, price, index, times, confirm_index, previous):
    return {
        "kind": kind,
        "price": float(price),
        "index": int(index),
        "time": pd.Timestamp(times[index]),
        "confirm_time": pd.Timestamp(times[confirm_index]),
        "deviation": float(abs(price - previous["price"])) if previous else None,
    }


def _pending(hi_price, hi_index, lo_price, lo_index, last, params, atr, n, times, depth):
    """
    未确认的候选枢轴：取上一枢轴的反向极值，并评估确认概率。
    

    """
    if last is None:
        kind, price, index = "high", hi_price, hi_index
    elif last["kind"] == "high":
        kind, price, index = "low", lo_price, lo_index
    else:
        kind, price, index = "high", hi_price, hi_index

    reversal = (hi_price - price) if kind == "low" else (price - lo_price)
    need = threshold(params, atr[-1], price)

    #反转幅度 / 确认阈值，截断 0~1  从候选极值已回撤的距离占“确认所需幅度”的比例，最接近成枢轴
    rev_ratio = float(np.clip(reversal / need, 0.0, 1.0)) if need > 0 else 0.0

    #候选极值距最新 K 线根数 /`depth` ，截断 0~1   极值维持越久越可能有效
    age_ratio = float(np.clip((n - 1 - index) / max(depth, 1), 0.0, 1.0))

    #|候选价 − 上一枢轴价| / 确认阈值，截断 0~1（首个枢轴取 1）  与上一枢轴价差越大越像有效波段
    ext_ratio = 1.0 if last is None else float(
        np.clip(abs(price - last["price"]) / need, 0.0, 1.0))
    
    #加权计算probability，这个pending的枢轴点成为确认的枢轴点的概率，仅供参考
    probability = float(np.clip(0.10 + 0.55 * rev_ratio + 0.20 * age_ratio
                                + 0.15 * ext_ratio, 0.01, 0.99))
    return {
        "kind": kind,
        "price": float(price),
        "index": int(index),
        "time": pd.Timestamp(times[index]),
        "probability": probability,
        "deviation": float(abs(price - last["price"])) if last else None,
        "bars_since": int(n - 1 - index),
        # 以下三个比例与阈值只用于候选快照记录（pivot_candidate），不改变确认逻辑
        "need": float(need),
        "rev_ratio": rev_ratio,
        "age_ratio": age_ratio,
        "ext_ratio": ext_ratio,
    }
