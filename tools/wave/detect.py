"""从 zigzag 枢轴数据识别波浪：默认分形 + DP 候选 + 波型匹配 + 评分排序。

识别边界（重要）：
- 待识别周期 T 的波浪，只在它的**父周期一条 leg 的时间窗口内**识别，绝不跨父浪 leg。
  父周期取 config.timeframes 里 T 的下一个更粗周期；父级相邻枢轴对即为父浪 leg。
- 父浪 leg 内本周期的全部枢轴折线，是这条 leg 的“基线”（每个窗口必存一条）；
  基线的 pattern 优先写它命中的真实波型，一条都不命中时才写通用模板 fractal。
  DP 再在同一窗口内切出其它候选划分，逐个匹配波型并按得分排序。

同样的分解在不同周期重复出现时：
- 父级枢轴会作为锚点注入子周期，所以子周期的窗口端点在时间上对齐父浪 leg，
  但子浪用的是子周期自己的枢轴，价格比例组合不同 —— 不是同一条波浪。
- 只在**同一周期内**用 signature（枢轴路径）+ pattern 去重，跨周期保留，各自成行。
"""

import json
import logging
import math

import pandas as pd

import common
import patterns as pt

logger = logging.getLogger("wave.detect")


def _softmax(scores, temperature):
    """同一窗口内候选的相对概率：exp(score / T) 归一化，返回与 scores 等长的概率列表。

    T 越小越尖锐。它是单调变换，不改变名次，只把绝对分换成「这条解释占多少概率质量」：
    0.9 分在「其余候选都 0.89」和「其余候选都 0.4」这两种情况下的可信度完全不同。
    """
    if not scores:
        return []
    t = max(float(temperature or 0.1), 1e-9)
    # 减去最大值只为数值稳定，不影响归一化结果
    top = max(scores)
    exps = [math.exp((score - top) / t) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def _entropy(probs):
    """归一化熵：0 = 只有一个候选说得通，1 = 所有候选一样可信（排序基本没有信息）。"""
    if len(probs) < 2:
        return 0.0
    total = -sum(prob * math.log(prob) for prob in probs if prob > 0)
    return float(total / math.log(len(probs)))


def _clean(points):
    """同类枢轴相邻时只保留更极端者（删掉一个枢轴后需要重新收敛）。

    zigzag 的 _dedupe_alternation 已保证严格交替，只有两种情况会留下同类相邻：
    相邻两个都是锁定枢轴、或都是父级注入的锚点枢轴（zigzag 选择全部保留并告警）。
    因此这里不是纯冗余，而是把这些保留项在波浪识别里收敛成一个。
    """
    cleaned = []
    for point in points:
        if cleaned and cleaned[-1]["kind"] == point["kind"]:
            more_extreme = (point["price"] > cleaned[-1]["price"] if point["kind"] == "high"
                            else point["price"] < cleaned[-1]["price"])
            if more_extreme:
                cleaned[-1] = point
            continue
        cleaned.append(point)
    return cleaned


def load_pivots(source, timeframe, start, end):
    """从 zigzag 库读取并整理已确认枢轴：同类相邻只保留更极端者。

    return: 已确认枢轴点序列，按时间排序 ，每个枢轴点为字典，包含 id, seq, kind, time, price
    """
    # seq 已从 pivot 表移除：在整周期枢轴上用 ROW_NUMBER 动态生成全局序号，
    # 供父浪 leg 排序/日志使用，不再落库到 wave。
    sql = """SELECT id, seq, kind, pivot_time, price FROM (
                 SELECT id, kind, pivot_time, price,
                        ROW_NUMBER() OVER (ORDER BY pivot_time, id) AS seq
                 FROM pivot
                 WHERE timeframe = ? AND is_confirmed = 1
             ) WHERE pivot_time >= ?"""
    args = [timeframe, common.utc_iso(start)]
    if end is not None:
        sql += " AND pivot_time < ?"
        args.append(common.utc_iso(end))
    sql += " ORDER BY pivot_time"
    points = []
    for row in source.execute(sql, args):
        points.append({"id": row["id"], "seq": row["seq"], "kind": row["kind"],
                       "time": pd.Timestamp(row["pivot_time"]), "price": float(row["price"])})

    # return前clean：类似枢轴相邻时只保留更极端者
    return _clean(points)


def parent_legs(source, parent_tf, start, end):
    """父周期相邻枢轴对 = 父浪 leg；返回 (leg_no, left, right, span)。

    右端点为父级 K 线开盘时间，极值可能落在该根 K 线内部，
    因此窗口上界取 right.time + 一个父周期，与 zigzag 的父子对齐口径一致。

    leg_no 仅作循环内局部标识，不落库；父浪 leg 由 wave 时间窗口与父周期枢轴推导。

    范围两端落在 leg 中间时，这里也会返回这两条“只有一半”的 leg，
    由调用方决定是否收缩掉（见 detect 里的 complete 过滤）。

    return: 父浪 leg 序列，每个 leg 为元组，包含（ leg_no, left, right, span）
    span 为该 leg 的时间窗口，即 right.time - left.time

    span解释：指「起点枢轴下标 + 腿数」确定的一段连续枢轴，例如`(6, 5)` 表示从第 6 个枢轴起、连续 5 条腿的那一段。顶层窗口是一段大 span，递归就是把它切成更小的 span。
       """

    # 读取父周期的枢轴点， 返回的每个枢轴点为字典，包含 id, seq, kind, time, price
    # 往前多取 4 个父周期：父浪 leg 用相邻父级枢轴对表示，若从 start 才开始取，
    # 范围内第一条 leg 的左枢轴会缺失，整条 leg 就凑不出来；多取几根作为余量，
    # 范围之外的 leg 由下面的 right.time + span <= start 过滤掉
    pivots = load_pivots(source, parent_tf, start - common.tf_delta(parent_tf) * 4, end)
    span = common.tf_delta(parent_tf)
    legs = []
    for index in range(len(pivots) - 1):
        left, right = pivots[index], pivots[index + 1]
        if right["time"] + span <= start:
            continue
        if end is not None and left["time"] >= end:
            break
        legs.append((left["seq"], left, right, span))
    return legs


def leg_category(legs_parent, index):
    """判断一条父浪 leg 是推动浪还是调整浪，决定子周期按 5 浪还是 3 浪去找。

    按道氏结构定：向上 leg 创出更高的高点才是顺势推动，没创新高就是逆势调整；
    向下 leg 创新低才是推动，否则是调整。

    只看 leg 自身方向（left 是低点就当推动）只在上涨行情里成立：
    下跌行情里每一个反弹的 b 浪都从左低点起算，会被误判成推动浪。

    序列开头不足两条 leg 时没有同类型的上一个枢轴可比，退回「顺方向即推动」。
    """
    _, left, right, _ = legs_parent[index]
    up = left["kind"] == "low"
    if index < 2:
        return "impulse" if up else "corrective"
    # leg i 的终点与本 leg 起点反向，所以 i-2 的终点就是「上一个同类型的枢轴」
    previous = legs_parent[index - 2][2]["price"]
    if up:
        return "impulse" if right["price"] > previous else "corrective"
        
    return "impulse" if right["price"] < previous else "corrective"


def _trim(points, max_legs, timeframe):
    """裁剪到「奇数条 leg 且不超过上限」。

    交替序列的浪数奇偶由首尾枢轴的类型决定，删内部枢轴只会成对改变数量；
    想翻转奇偶只能从首尾去掉一个端点（仍保持交替），所以这里按端点裁剪，
    每次去掉首尾中更不显著的一个。被裁掉的枢轴意味着该窗口超出识别能力，需告警。
    """
    points = list(points)
    # 确保： len(points) > 4至少 4 个枢轴点 ((len(points) - 1) > max_legs浪数大于上限) 或  (len(points) - 1) % 2 == 0浪数为奇数

    while len(points) > 4 and ((len(points) - 1) > max_legs or (len(points) - 1) % 2 == 0):
        legs = len(points) - 1
        reason = f"浪数 {legs} 超过上限 {max_legs}" if legs > max_legs else f"浪数 {legs} 为偶数"
        # 选择首尾中价格变化较大的一个
        head = abs(points[1]["price"] - points[0]["price"])
        tail = abs(points[-1]["price"] - points[-2]["price"])
        if head <= tail:
            dropped, edge = points.pop(0), "首部"
        else:
            dropped, edge = points.pop(), "尾部"
            
        logger.warning(
            "%s 窗口 %d 个枢轴（%s），裁掉%s枢轴 %s %s %.8f，剩 %d 个枢轴（%d 浪）",
            timeframe, legs + 1, reason, edge, common.utc_iso(dropped["time"]),
            dropped["kind"], dropped["price"], len(points), len(points) - 1)
    return points


def _break_points(points):
    """结构突破（break of structure）：标出上级折线的转折点下标。

    上行结构里低点跌破前一个低点 → 上行结构到此为止，窗口在最高点结束；
    下行结构里高点突破前一个高点 → 下行结构到此为止，窗口在最低点结束。
    这样每个窗口内部都不会出现“突破前高 / 跌破前低”的反向结构，
    窗口的首尾枢轴就是上一级折线的一个端点（上行低→高、下行高→低）。

    return: 转折点下标序列，首尾分别是 0 与 len(points) - 1
    """
    total = len(points)
    marks = [0]
    index = 0
    while index < total - 1:
        up = points[index + 1]["price"] > points[index]["price"]
        # extreme：本段走得最远的极值（up 是更高高点、down 是更低低点）
        # reference：上一个同类枢轴，价格越过它即结构反转
        extreme = index + 1
        reference = index
        cursor = index + 1
        broken = False
        while cursor + 1 < total:
            if up:
                if points[cursor]["price"] > points[extreme]["price"]:
                    extreme = cursor
                if points[cursor + 1]["price"] < points[reference]["price"]:
                    broken = True
                    break
                reference = cursor + 1
            else:
                if points[cursor]["price"] < points[extreme]["price"]:
                    extreme = cursor
                if points[cursor + 1]["price"] > points[reference]["price"]:
                    broken = True
                    break
                reference = cursor + 1
            cursor += 2
        # 没有反转就一直走到链尾
        marks.append(extreme if broken else total - 1)
        index = marks[-1]
    return marks


def split_windows(points, max_legs):
    """按结构突破把一条过长的枢轴链切成若干窗口，每个窗口是一条上级折线。

    切点就是 _break_points 给出的转折点，本身就是已有枢轴，所以不写库、不产生新 id；
    窗口首尾相接、不重叠，1 条腿的窗口也保留（由调用方按 MonoWave 处理）。

    窗口仍超过 max_legs 条腿时，对窗口自己再做一次结构突破细分；
    内部没有结构突破就切不动，原样返回，交给 _trim 裁剪端点并告警。
    """
    if len(points) < 4 or len(points) - 1 <= max_legs:
        return [points]

    marks = _break_points(points)
    if len(marks) < 3:
        # 整段没有内部结构突破，切不开
        return [points]

    windows = []
    for left, right in zip(marks, marks[1:]):
        window = points[left:right + 1]
        logger.info("切窗 %s ~ %s：%d 个枢轴（%d 浪）", window[0]["id"], window[-1]["id"],
                    len(window), len(window) - 1)
        if len(window) - 1 > max_legs:
            windows.extend(split_windows(window, max_legs))
        else:
            windows.append(window)
    return windows


def _segment(points, start, legs, cfg, category, degree):
    """截取 [start, start+legs] 的枢轴并构成一条波浪；不合规返回 None。
    合规条件：1. 价格变化不为 0 2. 价格变化方向交替 3. 价格变化比例在 min_leg_ratio 和 max_leg_ratio 之间
    return: 波浪对象
    """
    # 截取 [start, start+legs] 的枢轴点 （start,legs)=(11,5)
    wave_points = points[start:start + legs + 1]

    #区间越过数据末尾（tile 已保证，纯防御）
    if len(wave_points) < legs + 1:
        return None

    prices = [p["price"] for p in wave_points] #这一段的价格
    deltas = [prices[i + 1] - prices[i] for i in range(legs)] #legs=5， deltas=[p1-p0, p2-p1, p3-p2, p4-p3, p5-p4]

    #零长度腿： 两个枢轴同价；同时避免下一步`deltas[i]` 为 0 时除零
    if any(delta == 0 for delta in deltas):
        return None
    #方向交替：连续两根同向（涨-涨 / 跌-跌），不成折线
    if any(deltas[i] * deltas[i + 1] >= 0 for i in range(legs - 1)):
        return None
    #价格变化比例在 min_leg_ratio 和 max_leg_ratio 之间
    low_ratio = float(cfg.get("min_leg_ratio", 0.1))
    high_ratio = float(cfg.get("max_leg_ratio", 6.0))
    for i in range(legs - 1):
        ratio = abs(deltas[i + 1] / deltas[i])
        if ratio < low_ratio or ratio > high_ratio:
            return None

    #一条腿就是一个 MonoWave；PolyWave 至少要 3 个 MonoWave，不能承载单腿
    if legs == 1:
        left, right = wave_points[0], wave_points[1]
        return pt.MonoWave(left["id"], right["id"], left["time"], right["time"],
                           left["price"], right["price"], degree=degree,
                           start_kind=left.get("kind", ""), end_kind=right.get("kind", ""),
                           cfg=cfg)

    wave = pt.PolyWave.from_points(wave_points, cfg, category=category, degree=degree)
    return wave


class _Solver:
    """按跨度（起点下标 + 腿数）缓存最优波浪，切分打分与组装共用同一份结果。

    一条跨度有两种表示：
    - 叶子：这段枢轴本身就是一条 PolyWave（单腿是 MonoWave）；
    - 组合：把这段切成 3 段，各段递归求解后组成 MultiWave（层级 +1）。
    取得分更高的一种；层级超过 cfg.max_layer 时只用叶子。
    递归一定收敛：3 段中的每一段都严格短于父跨度，且必须落在 leg_counts 里。
    """

    def __init__(self, points, cfg, category, degree, allowed_patterns):
        self.points = points
        self.cfg = cfg
        self.category = category
        self.degree = degree
        self.allowed = list(allowed_patterns or [])
        self.max_layer = int(cfg.get("max_layer", 5))
        self.counts = sorted(count for count in cfg["leg_counts"]
                             if count % 2 == 1 and count >= 1)
        self.cache = {}

    def solve(self, start, legs):
        """返回 (得分, 波浪)；这一段切不出任何合规波浪时返回 None。"""
        key = (start, legs)
        if key in self.cache:
            return self.cache[key]

        best = None
        leaf = _segment(self.points, start, legs, self.cfg, self.category, self.degree)
        if leaf is not None:
            # 单腿用 mono 一定有分；多腿必须命中真实波型，否则这条跨度不成立
            leaf_score = self._score(leaf, legs)
            if leaf_score is not None:
                best = (leaf_score, leaf)

        if legs >= 5:
            for parts in self._triples(legs):
                subwaves = []
                for offset, part in parts:
                    child = self.solve(start + offset, part)
                    if child is None:
                        break
                    subwaves.append(child[1])
                else:
                    if 1 + max(sub.layer for sub in subwaves) > self.max_layer:
                        continue
                    wave = pt.MultiWave(subwaves, self.cfg, category=self.category,
                                        degree=self.degree)
                    score = self._score(wave, legs)
                    # 拼出来的结构同样要命中真实波型才成立
                    if score is None:
                        continue
                    if best is None or score > best[0]:
                        best = (score, wave)

        self.cache[key] = best
        return best

    def score(self, start, legs):
        """切分打分用的入口：返回该跨度的最高得分，切不出来时为 None。"""
        solved = self.solve(start, legs)
        return None if solved is None else solved[0]

    def _score(self, wave, legs):
        """段落得分：取全部允许波型里的最高分；一个都不匹配时返回 None，该段不成立。

        不能用 fractal 兜底：fractal 没有 hard 规则，任何方向交替的折线都能得分，
        方案数就只跟枢轴数有关、与真实形态无关，不合理的 3 浪/5 浪会被反复拿来切分。
        """
        metrics = (wave.best_pattern(["mono"]) if legs == 1
                   else wave.best_pattern(self.allowed))
        return metrics[0]["score"] if metrics else None

    def _triples(self, legs):
        """把一段切成 3 段的全部组合（各段浪数 ∈ leg_counts），返回各段的 (相对起点, 腿数)。"""
        sizes = [count for count in self.counts if count < legs]
        triples = []
        for first in sizes:
            for second in sizes:
                third = legs - first - second
                if third not in sizes:
                    continue
                triples.append(((0, first), (first, second), (first + second, third)))
        return triples


def tile(points, cfg, score_segment):
    """枚举所有能把整段枢轴切满的切分方案，按腿加权得分从高到低排序。

    一种方案是一组首尾相接的 (start, legs)：
    - 单段 [(0, 13)]        ：这段枢轴就是一条 13 浪的 PolyWave；
    - 多段 [(0,3),(3,3),(6,5)]：这条大浪由 3 个子浪组成，即 MultiWave。

    方案得分 = Σ(该段腿数 × 该段最高分) / Σ该段腿数，即**腿加权平均**（单腿段用 mono）。
    - 不能求和：k 段就多 k 个加分项，「切得越碎」天然占优；
    - 不能用段平均：段平均让 mono 段只付出 1/k 的代价，等于让无证据的腿免费占用区间。
      实测同一窗口 [(0,1),(1,1),(2,3)] 的 (2,3) 段得分 0.740，段平均后只剩 0.247，
      而跳过 mono 段又会让它变成 0.740、反超一条记录完整的 5 浪（0.585）；
    - 腿加权取两者之间：0.444，代价与「无证据的腿」的占比成正比。

    return: 切分方案列表，每个方案为 (start, legs) 列表，按腿加权得分降序
    """
    points_length = len(points)
    if points_length < 4:
        return []
    logger.info("points_length: %d", points_length)
    # 从小到大排序，先切小浪  "leg_counts": [1, 3, 5, 7, 9, 11, 13]
    counts = sorted(count for count in cfg["leg_counts"] if count % 2 == 1 and count >= 1)

    last = points_length - 1
    # plans[start]：从 start 一路切到末枢轴的全部方案，
    # 每项为 (得分×腿数之和, 腿数之和, 段数, ((start, legs), ...))。
    # 比较用 得分×腿数之和 / 腿数之和；末枢轴是空方案，三项都是 0，供最后一个可切段接上
    plans = {last: [(0.0, 0, 0, ())]}

    for start in range(last - 1, -1, -1): # 从后往前遍历，range(start, stop, step)从倒数第二个开始，直到0，步长为 -1
        options = []
        for legs in counts:
            end = start + legs
            if end > last:
                #counts 升序，这一档已经越过末枢轴，后面更长的档只会更远
                break
            if end not in plans:
                #落点切不到末枢轴，但更长的一档落点更远，仍可能切到，所以只跳过这一档
                continue

            #这一段的得分由 _Solver 给出：叶子与递归组合里取最高分，
            #即使 fractal 分低、但符合某个具体波型，也不会被低估
            score = score_segment(start, legs)
            if score is None:
                continue

            #当前段的得分按腿数加权累加到「落点之后整条链」，腿数与段数同步累加
            options.extend((score * legs + rest_sum, legs + rest_legs, 1 + rest_count,
                            ((start, legs),) + rest)
                           for rest_sum, rest_legs, rest_count, rest in plans[end])

        if options:
            options.sort(key=lambda item: item[0] / item[1], reverse=True)
            plans[start] = options

    # 首枢轴切不动时向后顺延（旧实现里的 skip），取最早能切到末枢轴的那个起点
    for start in range(last):
        if start not in plans:
            continue
        logger.info("切分枢轴（从第 %d 个起，共 %d 个）：%s", start, points_length - start,
                    " | ".join(f"{common.utc_iso(point['time'])} {point['kind']} "
                               f"{point['price']:.2f}" for point in points[start:]))
        logger.info("切分：从第 %d 个枢轴切起，共 %d 种方案，最高腿加权分 %.4f",
                    start, len(plans[start]), plans[start][0][0] / plans[start][0][1])
        for order, (total, legs_total, count, pieces) in enumerate(plans[start], 1):
            logger.info("  方案 %d：腿加权分 %.4f（%d 段 / %d 腿）%s",
                        order, total / legs_total, count, legs_total, list(pieces))
        return [list(pieces) for _, _, _, pieces in plans[start]]
    logger.info("切分：整段 %d 个枢轴没有能切满的方案", points_length)
    return []


def _assemble(plan, cfg, category, degree, solver, points):
    """把一种切分方案构造成一条波浪。

    plan: tile() 返回的一种方案，如 [(0, 3), (3, 3), (6, 5)]。规则：
    - 单段 [(0,13)] → 直接取这一段的叶子波浪（PolyWave / MonoWave）。
      不能交给 solver.solve：solve 会在同一跨度里再比一次「叶子 vs 组合」，
      组合分更高时返回的是 MultiWave，于是「平铺的 13 浪」这个假设
      永远进不了候选池，等于把一种合法解释从候选里删掉了；
    - 每段都只有 1 条腿 [(0,1),(1,1),…] → n 个 MonoWave 组成的 PolyWave，
      也就是默认分形本身（signature 与默认那条完全一致，落库时会跳过）；
    - 其余 [(0,3),(3,3),(6,5)] → 各段先由 _Solver 递归求解（子段可能本身就是
      MultiWave），再组成 MultiWave：它的每条 leg 就是一段子浪，层级比子浪深一层。
    """
    # 单段方案代表“这条跨度整体就是一条波浪”，必须取叶子本身
    if len(plan) == 1:
        start_index, legs = plan[0]
        return _segment(points, start_index, legs, cfg, category, degree)

    subwaves = []
    #循环切分方案，构造子浪：[(0,3),(3,3),(6,5)]
    for start_index, legs in plan:
        solved = solver.solve(start_index, legs)
        if solved is None:
            return None
        subwaves.append(solved[1])

    if all(wave.leg_count == 1 for wave in subwaves):
        return pt.PolyWave(subwaves, cfg, category=category, degree=degree)
    if len(subwaves) % 2 == 0:
        #MultiWave 要求奇数个子浪；窗口已裁剪到奇数浪，正常不会出现
        logger.warning("切分 %s 有 %d 段，构不成 MultiWave，跳过", plan, len(subwaves))
        return None

    #其他情况，构造MultiWave对象
    return pt.MultiWave(subwaves, cfg, category=category, degree=degree)


def _store(conn, timeframe, degree, wave, metrics, rank,
           parent_tf=None, parent_wave_id=None):
    """写入一条波浪及其枢轴关联；同周期同 signature 同波型同父浪已存在则更新。"""
    signature = wave.signature
    points = wave.pivots()
    price_ratios = wave.price_ratios
    duration_ratios = wave.duration_ratios
    row = conn.execute(
        """SELECT id FROM wave
           WHERE timeframe = ? AND signature = ? AND pattern = ? AND parent_wave_id IS ?""",
        (timeframe, signature, metrics["pattern"], parent_wave_id)).fetchone()
    payload = (
        timeframe, degree, wave.direction, wave.leg_count, wave.category, wave.layer,
        metrics["pattern"], points[0]["id"], points[-1]["id"],
        common.utc_iso(points[0]["time"]), common.utc_iso(points[-1]["time"]),
        wave.net,
        json.dumps([round(value, 6) for value in price_ratios]),
        json.dumps([round(value, 6) for value in duration_ratios]),
        metrics["price_score"], metrics["duration_score"], metrics["rule_score"],
        # structure_score / coverage_score 两个维度已从评分中删除，列保留但写 NULL，
        # 供旧数据与新数据在 SQL 里区分（新数据这两列恒为 NULL）
        None, None, metrics["score"],
        rank, signature, parent_tf, parent_wave_id,
        # 同窗口的相对概率：子浪（递归落库）没有独立的候选集合，这三个字段为 None
        metrics.get("prob"), metrics.get("margin"), metrics.get("entropy"),
        # 结构类型：mono / poly / multi（layer 区分不了同层 MultiWave 与 PolyWave）
        "multi" if isinstance(wave, pt.MultiWave)
        else ("poly" if isinstance(wave, pt.PolyWave) else "mono"),
    )
    if row is None:
        cursor = conn.execute(
            """INSERT INTO wave
               (timeframe, degree, direction, leg_count, category, layer, pattern,
                start_pivot_id, end_pivot_id, start_time, end_time, net_change,
                price_ratios, duration_ratios, price_score, duration_score, rule_score,
                structure_score, coverage_score, score, rank, signature,
                parent_tf, parent_wave_id, prob, margin, entropy, structure)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                       ?, ?, ?, ?)""",
            payload)
        wave_id = cursor.lastrowid
    else:
        wave_id = row["id"]
        conn.execute(
            """UPDATE wave SET degree = ?, direction = ?, leg_count = ?, category = ?,
                 layer = ?, pattern = ?, start_pivot_id = ?, end_pivot_id = ?,
                 start_time = ?, end_time = ?, net_change = ?,
                 price_ratios = ?, duration_ratios = ?, price_score = ?, duration_score = ?,
                 rule_score = ?, structure_score = ?, coverage_score = ?, score = ?,
                 rank = ?, parent_tf = ?, parent_wave_id = ?,
                 prob = ?, margin = ?, entropy = ?, structure = ?
               WHERE id = ?""",
            (payload[1], payload[2], payload[3], payload[4], payload[5], payload[6], payload[7],
             payload[8], payload[9], payload[10], payload[11], payload[12], payload[13],
             payload[14], payload[15], payload[16], payload[17], payload[18], payload[19],
             payload[20], payload[22], payload[23],
             payload[24], payload[25], payload[26], payload[27], wave_id))

    conn.execute("DELETE FROM wave_pivot WHERE wave_id = ?", (wave_id,))
    rows = []
    for index, point in enumerate(points):
        leg = wave.child_legs[index - 1] if index >= 1 else None
        rows.append((
            wave_id, point["id"], index,
            "0" if index == 0 else leg.label,
            leg.direction if leg else None,
            None if index < 2 else round(price_ratios[index - 2], 6),
            None if index < 2 or index - 2 >= len(duration_ratios)
            else round(duration_ratios[index - 2], 6),
        ))
    conn.executemany(
        """INSERT INTO wave_pivot
           (wave_id, pivot_id, seq, label, leg_direction, price_ratio, duration_ratio)
           VALUES (?, ?, ?, ?, ?, ?, ?)""", rows)
    return wave_id


def _fallback_metrics(wave):
    """没有匹配到任何波型时的兜底指标：只用几何分，波型记 fractal。"""
    return {
        "pattern": "fractal", "price_score": wave.price_score,
        "duration_score": wave.duration_score, "rule_score": None,
        "score": wave.price_score}


def _child_metrics(wave, allowed_patterns):
    """子浪的存储指标：具体波型优先（同继承链只留最特化那个），否则退回默认分形。"""
    metrics = wave.best_pattern(allowed_patterns) or wave.best_pattern(["fractal"])
    if not metrics:
        return _fallback_metrics(wave)
    keep = set(pt.most_specific([item["pattern"] for item in metrics]))
    for item in metrics:
        if item["pattern"] in keep:
            return item
    return metrics[0]


def _store_tree(conn, timeframe, degree, wave, metrics, rank, parent_tf,
                allowed_patterns, parent_wave_id=None):
    """写一条波浪，并把它的子浪递归落库（子浪的 parent_wave_id 指向这条波浪）。

    MultiWave 的每条子浪本身就是一条波浪，单独占一行，因此父子关系与 layer 都能从库里查到；
    PolyWave 的 MonoWave 只是 leg，不单独落库。
    """
    wave_id = _store(conn, timeframe, degree, wave, metrics, rank,
                     parent_tf, parent_wave_id)
    if isinstance(wave, pt.MultiWave):
        for sub in wave.subwaves:
            # 单腿子浪只是这条 MultiWave 的一条 leg，不单独落库（也没有推动/调整类别）
            if sub.leg_count < 3:
                continue
            _store_tree(conn, timeframe, degree, sub, _child_metrics(sub, allowed_patterns),
                        None, parent_tf, allowed_patterns, wave_id)
    return wave_id


def _store_monos(conn, timeframe, degree, window, parent_tf, cfg):
    """父浪 leg 内本周期枢轴不足 4 个时，按相邻枢轴逐腿存 MonoWave。

    2 个枢轴 = 1 条 leg → 1 条；3 个枢轴 = 2 条 leg → 各存一条。
    这样每个已确认枢轴都至少被一条波浪覆盖，不会留下“无人认领”的空档。
    """
    if len(window) < 2:
        logger.warning("%s 父浪 leg 窗口只有 %d 个枢轴，构不成 MonoWave，跳过",
                       timeframe, len(window))
        return
    # 类别与整窗口径一致：窗口从低点起（上涨 leg）算推动，否则算调整
    category = "impulse" if window[0].get("kind") == "low" else "corrective"
    for left, right in zip(window, window[1:]):
        wave = pt.MonoWave(left["id"], right["id"], left["time"], right["time"],
                           left["price"], right["price"], degree=degree,
                           start_kind=left.get("kind", ""), end_kind=right.get("kind", ""),
                           cfg=cfg)
        # MonoWave 构造时类别固定为 both，落库要按窗口方向归到推动/调整
        wave.category = category
        metrics = wave.best_pattern(["mono"]) or [_fallback_metrics(wave)]
        # MonoWave 是最小粒度，不参与排名，统一 rank=1
        _store(conn, timeframe, degree, wave, metrics[0], 1, parent_tf)


def _remove_waves(conn, timeframe, start_iso, end_iso):
    """删除范围内未锁定的波浪连同它们的递归子浪，按 layer 升序（先子浪后父浪）删。

    parent_wave_id 是 ON DELETE SET NULL 外键：先删父浪会把子浪的父指针置空，
    而唯一键 ux_wave 用 COALESCE(parent_wave_id, 0) 参与比较，
    不同父浪下 signature + pattern 相同的子浪置空后就会撞键（UNIQUE constraint failed），
    所以必须先把子浪删干净再删父浪。layer = 1 + 最深子浪，子浪的 layer 恒小于父浪，
    按 layer 升序删即可保证这一点。

    return: 删除的行数
    """
    where = "w.timeframe = ? AND w.locked = 0 AND w.end_time >= ?"
    args = [timeframe, start_iso]
    if end_iso is not None:
        where += " AND w.start_time < ?"
        args.append(end_iso)
    rows = conn.execute(
        f"""WITH RECURSIVE doomed(id) AS (
                SELECT w.id FROM wave AS w WHERE {where}
                UNION
                SELECT child.id FROM wave AS child
                JOIN doomed ON child.parent_wave_id = doomed.id WHERE child.locked = 0)
            SELECT wave.layer, wave.id FROM doomed JOIN wave ON wave.id = doomed.id
            ORDER BY wave.layer""", args).fetchall()

    removed = 0
    for row in rows:
        removed += conn.execute("DELETE FROM wave WHERE id = ?", (row["id"],)).rowcount
    conn.commit()
    return removed


def detect(conn, source, config, timeframe, start, end):
    """识别指定周期在时间范围内的波浪并落库；枢轴从 zigzag 库只读获取。"""
    cfg = config["waves"]
    # 评分口径（比例/时长容忍度）统一由 config 决定，波型规则在这里一次性接到配置上
    pt.configure(cfg)
    pattern_names = list(cfg.get("patterns", []))
    degree, ordered = common.timeframe_degree(config, timeframe)

    # 父周期：当前周期的下一个周期（如果有）
    index = ordered.index(timeframe)
    parent_tf = ordered[index + 1] if index + 1 < len(ordered) else None

    # 识别前先清理，只清理与本次范围重叠的未锁定波浪，窄范围回放不会抹掉其它时段的结果
    start_iso = common.utc_iso(start)
    end_iso = common.utc_iso(end) if end is not None else None
    removed = _remove_waves(conn, timeframe, start_iso, end_iso)

    # load对应的枢轴点序列
    points = load_pivots(source, timeframe, start, end)
    logger.info("%s 枢轴 %d 个（%s ~ %s）", timeframe, len(points),
                common.utc_iso(start), common.utc_iso(end) if end else "最新")
    if len(points) < 4: # 一个3浪波型都需要4个，不足 4 个，无法识别波浪
        logger.warning("%s 枢轴不足 4 个，无法识别波浪", timeframe)
        return {"timeframe": timeframe, "removed": removed, "parent_legs": 0}

    # 读取父周期的leg序列， 返回的每个leg为元组，包含 (leg_no, left枢轴点, right枢轴点, span)
    legs_parent = parent_legs(source, parent_tf, start, end) if parent_tf else []

    # 范围端点常落在父浪 leg 中间：那半条 leg 的窗口只剩一端，识别出的是 leg 的碎片，
    # 却仍按整条 leg 的类别去匹配波型，所以收缩到 leg 边界——只保留完整落在范围内的 leg。
    has_parent_pivots = bool(legs_parent)
    if legs_parent:
        complete = [leg for leg in legs_parent
                    if leg[1]["time"] >= start
                    and (end is None or leg[2]["time"] + leg[3] <= end)]
        if len(complete) < len(legs_parent):
            logger.info("%s 识别范围两端未对齐父浪 leg，忽略 %d 条不完整的父浪 leg",
                        timeframe, len(legs_parent) - len(complete))
        legs_parent = complete

    max_legs = max(cfg["leg_counts"])

    # 构建待识别的波浪序列，每个波浪为元组，包含 leg_no, category, window
    # window 为该窗口内全部本周期枢轴形成的折线（裁剪到奇数浪）
    # 识别窗口内至少 4 个枢轴点，否则不识别
    groups = []
    if parent_tf and legs_parent:
        # 子周期：每个父浪 leg 一个窗口；识别绝不跨父浪 leg
        for index, (leg_no, left, right, span) in enumerate(legs_parent):
            upper = right["time"] + span
            #将左边时间到右边时间之间的枢轴点筛选出来，组成[p1, p2, ..., pN]
            window = [p for p in points if left["time"] <= p["time"] < upper]
            if len(window) < 4:
                # 父级 leg 在本周期只有 1~2 条腿，构不成默认分形（至少 3 腿），
                # 但枢轴不能漏：按相邻枢轴逐腿存 MonoWave
                _store_monos(conn, timeframe, degree, window, parent_tf, cfg)
                continue
            # 类别按这条 leg 在父级结构里的角色定（创新高/新低才算推动），与 --rang 无关；
            # 不能按 leg_no 的奇偶推，那等于默认“整个数据集的第一条 leg 向上”
            category = leg_category(legs_parent, index)
            # 窗口内枢轴超过上限时，先用结构突破细分；切不动就整段交给 _trim 裁剪
            splitwindows = split_windows(window, max_legs)

            for piece in splitwindows:
                if len(piece) >= 4:
                    groups.append((leg_no, category, piece))
                else:
                    # 结构突破切出的短碎片（1~2 条腿）构不成波型，按 MonoWave 存，别漏掉枢轴
                    _store_monos(conn, timeframe, degree, piece, parent_tf, cfg)
    else:
        # 有父周期、范围内也有父级枢轴，但没有一条完整的父浪 leg（范围比一条 leg 还短）：
        # 按整段识别就等于跨父浪 leg，宁可不识别
        if parent_tf and has_parent_pivots:
            logger.warning("%s 范围内没有完整的父浪 leg，跳过识别", timeframe)
        else:
            # 没有可参考的父浪 leg（顶层周期，或本范围内父级没有枢轴）：
            # 用结构突破把整段枢轴切成窗口，不再依赖 DP 的最优划分
            parent_tf = None
            splitwindows = split_windows(points, max_legs)

            # 顶层窗口之间没有父子关系，类别按窗口自身方向定（从低点起算推动）
            for ordinal, window in enumerate(splitwindows, 1):
                if len(window) < 4:
                    # 一条腿的窗口（例如突破前的最后一冲）构不成波型，
                    # 按 MonoWave 存，保证每个枢轴都被波浪覆盖
                    _store_monos(conn, timeframe, degree, window, parent_tf, cfg)
                    continue
                category = "impulse" if window[0]["kind"] == "low" else "corrective"
                groups.append((ordinal, category, window))

    # 候选与排序：top_k 保底（前 top_k 名一定保留），score_threshold 额外放行超出 top_k 的高分候选。
    # 二者是「或」：分数低于阈值但排在 top_k 内的候选仍然保留，`--top N` 才有东西可画。
    top_k = int(cfg.get("top_k", 10))
    raw_threshold = cfg.get("score_threshold")
    threshold = float(raw_threshold) if raw_threshold is not None else None

    # 识别每个波浪
    for leg_no, category, window in groups: #leg_no 仅作循环内局部区分，不再落库

        # 1) 基线：窗口内全部本周期枢轴连成的折线（裁剪到奇数浪）。
        #    先按真实波型匹配，命中就把 pattern 写成真实波型（例如 zigzag_3），
        #    一条都不命中时才退回通用模板 fractal；它与候选走同一套打分与排名。
        default_points = _trim(window, max_legs, timeframe)
        if len(default_points) < 4:
            continue

        # 类别由父浪 leg 的奇偶决定，因此只匹配同类别波型（推动/调整不能互相冒充）
        allowed_patterns = [name for name in pattern_names
                            if name in pt.PATTERNS
                            and pt.PATTERNS[name].category in (category, "both")]

        default_wave = pt.PolyWave.from_points(default_points, cfg, category=category,
                                               degree=degree)
        metrics = default_wave.best_pattern(allowed_patterns)
        keep = set(pt.most_specific([item["pattern"] for item in metrics]))
        metrics = [item for item in metrics if item["pattern"] in keep]
        if metrics:
            best_default = metrics[0]
        else:
            fallback = default_wave.best_pattern(["fractal"])
            best_default = fallback[0] if fallback else {
                "pattern": "fractal", "price_score": default_wave.price_score,
                "duration_score": default_wave.duration_score, "rule_score": None,
                "score": default_wave.price_score}

        default_id = _store(conn, timeframe, degree, default_wave, best_default, 1,
                            parent_tf)
        # 排名：基线与候选一起按得分从高到低排 1..N，不占固定名次
        ranking = [(float(best_default["score"] or 0.0), default_id)]

        # 2) 候选：在基线的同一段枢轴上，枚举全部切分方案（按平均分降序），
        #    每种方案构造一条波浪再匹配波型。
        # 识别波浪
        rows = []

        # 每个窗口一个求解器：同一跨度只算一次，叶子与递归组合都缓存
        solver = _Solver(default_points, cfg, category, degree, allowed_patterns)

        # 划分窗口为多条波浪：单段方案是一条 PolyWave，多段方案是一条 MultiWave
        for plan in tile(default_points, cfg, solver.score):
            wave = _assemble(plan, cfg, category, degree, solver, default_points)
            if wave is None:
                continue
            if wave.signature == default_wave.signature:
                continue  # 与基线同划分、同波型，已经作为基线存过

            # 识别波型:返回波型列表，每个波型包含 pattern, price_score, duration_score, rule_score, score
            metrics = wave.best_pattern(allowed_patterns)

            # 同一结构同时命中通用波型与特化版本时（zigzag_n 与 zigzag），只留更特化（继承链末端）的那个
            keep = set(pt.most_specific([item["pattern"] for item in metrics]))

            # 存储候选波型
            rows.extend((wave, item) for item in metrics if item["pattern"] in keep)

        # 去重（同一条枢轴路径 + 同一波型只留一条），保持得分降序；这就是本窗口的完整候选池
        rows.sort(key=lambda pair: pair[1]["score"], reverse=True)
        pool = []
        seen = set()
        for wave, item in rows:
            key = f"{wave.signature}|{item['pattern']}"
            if key in seen:
                continue
            seen.add(key)
            pool.append((wave, item))

        # 3) 相对概率：softmax 在**截断之前**、对本窗口全部候选（含默认分形基线）归一化。
        #    顺序很重要：先截断再 softmax，被丢掉的候选不占概率质量，p_top1 会虚高。
        #    这三个量只在同一窗口内可比，跨窗口不能直接比。
        window_scores = [float(best_default["score"] or 0.0)] + [item["score"] for _, item in pool]
        probs = _softmax(window_scores, cfg.get("softmax_temperature", 0.1))
        # margin 取全窗口（含基线）第一与第二名的分差；只有一个候选时没有第二名，记 None
        ordered = sorted(window_scores, reverse=True)
        margin = ordered[0] - ordered[1] if len(ordered) > 1 else None
        entropy = _entropy(probs)
        best_default.update({"prob": probs[0], "margin": margin, "entropy": entropy})

        default_id = _store(conn, timeframe, degree, default_wave, best_default, 1,
                            parent_tf)
        # 排名：基线与候选一起按得分从高到低排 1..N，不占固定名次
        ranking = [(float(best_default["score"] or 0.0), default_id)]

        # 4) 截断：「或」关系——前 top_k 名一定保留（保证 --top N 有东西可画），
        #    超出 top_k 的候选只有得分达到阈值才继续保留。
        kept = 0
        for (wave, item), prob in zip(pool, probs[1:]):
            if kept >= top_k and threshold is not None and item["score"] < threshold:
                continue
            kept += 1
            item = dict(item, prob=prob, margin=margin, entropy=entropy)
            wave_id = _store_tree(conn, timeframe, degree, wave, item, kept,
                                  parent_tf, allowed_patterns)
            ranking.append((float(item["score"] or 0.0), wave_id))

        # 名次落库：得分最高的那条是 1，fractal 按它的得分参与排名
        ranking.sort(key=lambda pair: pair[0], reverse=True)
        for rank_no, (_, wave_id) in enumerate(ranking, 1):
            conn.execute("UPDATE wave SET rank = ? WHERE id = ?", (rank_no, wave_id))

    # 3) 父子关系只在递归组装时产生：子浪的 parent_wave_id 指向所属 MultiWave 行，
    #    不再跨周期回填（同一父浪 leg 里可能有多条波浪，无法唯一确定归属）。
    conn.commit()

    # 4) 统计识别结果
    logger.info("%s 识别窗口 %d 个，清理旧波浪 %d 条", timeframe, len(groups), removed)

    return {"timeframe": timeframe, "removed": removed, "parent_legs": len(groups)}
