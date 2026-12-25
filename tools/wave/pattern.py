"""波型引擎：波浪对象、规则对象与波型基类，不含任何具体波型。

本模块只提供机制，具体波型一律放在同级的 `patterns/` 目录里，一个文件一个模型：

- 腿         ：Leg，一条折线，只属于上级波浪；
- 规则       ：WaveRule + hard()/soft()，以及计算比例的辅助函数；
- 波型基类   ：WavePattern（匹配/打分/继承链），MonoWavePattern 与 FractalPattern
               也是注册在案的波型，因此它们同样各占一个文件；
- 波浪对象   ：Wave / MonoWave / PolyWave / MultiWave；
- 注册表     ：REGISTRY，由包入口 `patterns/__init__.py` 在发现波型文件时写入。

`Wave.best_pattern` 与 `_subdivides_corrective` 需要查注册表，所以 REGISTRY 放在这里，
包入口把它别名成 PATTERNS（同一个 dict，不是拷贝）。
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

FIBONACCI = (0.236, 0.382, 0.5, 0.618, 0.786, 0.886, 1.0, 1.272, 1.414, 1.618, 2.0, 2.618, 3.618, 4.236)

LETTERS = "abcdefghijklmnopqrstuvwxyz"

# 波型注册表：名字 -> 波型实例，由包入口按目录自动发现后写入
REGISTRY = {}

# 评分口径：比例/时长与目标的贴合容忍度（对数尺度的标准差）。
# 统一由 config.waves 提供，波型文件里不再各写一套数字——否则同一个波型换个文件就变宽变严，
# 分数在波型之间没法比较。detect 每次运行前用 configure() 覆盖，这里只是独立使用时的默认值。
SCORING = {"fib_tolerance": 0.15, "time_tolerance": 0.20}


def configure(cfg):
    """用 config.waves 覆盖评分口径；只认 SCORING 里已有的键，缺省保持默认。"""
    for key in SCORING:
        value = cfg.get(key)
        if value is not None:
            SCORING[key] = float(value)
    return dict(SCORING)


def ratio_tolerance():
    """比例类规则的统一容忍度。

    对数尺度：比值偏离目标约 5% 时得分 0.61，偏离 15% 基本归零。
    取值必须明显小于目标的间距，否则相邻目标连成一个平台，
    “贴不贴目标”就不再影响得分（旧值 0.15 时随便一个比例都有 46.7% 概率拿到 0.8）。
    """
    return SCORING["fib_tolerance"]


def time_tolerance():
    """时长类规则的统一容忍度。

    时间关系比价格关系噪声大，默认单独配置，通常比 ratio_tolerance 略宽。
    """
    return SCORING["time_tolerance"]


# --------------------------------------------------------------------------- 腿


class Leg:
    """一条腿：两个枢轴点之间的单一折线，不含任何内部结构。

    与 subwave 的区别：
    - subwave 是 leg 的下级分形，可以是 MonoWave / PolyWave / MultiWave；
    - leg 只描述“从 left 到 right 的一条直线”，它属于**上一级**波浪。
    因此一个 5 子浪的 MultiWave 在上级波浪里仍然只是一条 leg。

    折线一旦确定就不再变化，几何量在构造时一次算好。
    """

    def __init__(self, left_pivot_id, right_pivot_id, left_time, right_time,
                 left_price, right_price, label="", index=0,
                 left_kind="", right_kind="", wave=None):
        self.left_pivot_id = left_pivot_id
        self.right_pivot_id = right_pivot_id
        self.left_time = left_time
        self.right_time = right_time
        self.left_price = float(left_price)
        self.right_price = float(right_price)
        self.label = label              # 在本级波浪中的标签（推动浪 1..9 / 调整浪 a..z）
        self.index = index              # 在本级波浪中的序号（1 起）

        self.left_kind = left_kind      #起点枢轴是高点还是低点
        self.right_kind = right_kind    #终点枢轴是高点还是低点

        self.wave = wave                # 对应的子浪本体，规则需要看内部结构时用它

        self.net = self.right_price - self.left_price
        self.length = abs(self.net)
        self.duration = float((self.right_time - self.left_time).total_seconds())

        # 方向：up | down | flat
        self.direction = "up" if self.net > 0 else "down" if self.net < 0 else "flat"

    def mirrored(self):
        """价格取反：下跌波浪借上涨形态的规则来评估。"""
        return Leg(self.left_pivot_id, self.right_pivot_id, self.left_time, self.right_time,
                   -self.left_price, -self.right_price, self.label, self.index,
                   self.left_kind, self.right_kind, self.wave)

    def pivots(self):
        """两个端点，供 Wave.pivots() 拼接。"""
        return [
            {"id": self.left_pivot_id, "time": self.left_time,
             "price": self.left_price, "kind": self.left_kind},
            {"id": self.right_pivot_id, "time": self.right_time,
             "price": self.right_price, "kind": self.right_kind},
        ]


# --------------------------------------------------------------------------- 规则


@dataclass
class WaveRule:
    name: str
    severity: str                 # hard | soft
    waves: object                 # 规则选取的 leg：（1，2，5）序号元组 / `"impulse"` /`"correction"`、`"first"` /`"last"` /`"first+1"` /`"last-1"`选择器字符串 / () 整条序列 / callable lambda legs: [legs[-1], legs[-2]] or lambda [3-2,2*3]
    fn: object                    # hard: -> bool；soft: -> float 0~1
    message: str = ""
    weight: float = 1.0


def hard(name, waves, fn, message=""):
    return WaveRule(name, "hard", waves, fn, message)


def soft(name, waves, fn, message="", weight=1.0):
    return WaveRule(name, "soft", waves, fn, message, weight)


def _near(value, targets, tolerance=None):
    """值域贴合度：与 targets 中任一目标在对数尺度上的高斯贴近程度。

    tolerance：对数尺度的标准差，省略时取 ratio_tolerance()（config 的统一口径）。
    数值越大越宽松。targets 之间不应比 tolerance 更密，否则相邻目标会连成一个平台。

    return: 0~1，1 表示正好落在某个目标上，0 表示远离所有目标。
    """

    #防御性检查 ：value 不能为空且为有限值
    if value is None or not np.isfinite(value) or value <= 0:
        return 0.0
    if tolerance is None:
        tolerance = ratio_tolerance()
    #对数变换：将值转换为对数尺度，使高斯分布更符合实际数据分布的特征
    x = math.log(value)

    #for 对每个 target 算高斯相似度，取最大值
    #math.exp(-((x - math.log(t)) ** 2) / (2 * tolerance ** 2)) 表示高斯相似度，值越大表示越贴近
    return float(max(math.exp(-((x - math.log(t)) ** 2) / (2 * tolerance ** 2)) for t in targets))


def _band(value, low, high):
    """值域贴合度：与 [low, high] 区间内的值在对数尺度上的高斯贴近程度。
    
    result: 0~1，1 表示完全贴近这个区间band，0 表示完全远离开。"""

    #防御性检查 ：value 不能为空且为有限值
    if value is None or not np.isfinite(value):
        return 0.0
    #区间内 → 满分
    if low <= value <= high:
        return 1.0
    
    #区间外 → 线性衰减 区间前用low，区间后用high
    edge = low if value < low else high

    #value<low 越靠近low，结果越接近1，越接近0，结果越接近0
    #value>high 越靠近high，结果越接近1，越接近2倍high，结果越接近0，超过2倍high，结果为0
    result = 1.0 - abs(value - edge) / max(abs(edge), 1e-9)
    return float(max(0.0, result))


# --------------------------------------------------------------------------- 规则辅助


def _mean_near(values, targets, tolerance=None):
    """一组比例各自与同一组目标的贴合度均值；空集合返回 0。

    tolerance 省略时取 ratio_tolerance()；时长类规则显式传 time_tolerance()。
    """
    values = [value for value in values if value and np.isfinite(value)]
    if not values:
        return 0.0
    return float(np.mean([_near(value, targets, tolerance) for value in values]))


def _trend_progress(legs):
    """推动 leg（1,3,5…）依次越过前一推动 leg 的终点：整体沿同一方向延伸。

    3 浪时即 ZigZag3 的「c 越过 a 终点」。
    """
    impulses = legs[::2]
    return all(current.right_price > previous.right_price
               for previous, current in zip(impulses, impulses[1:]))


def _no_full_retrace(legs):
    """调整 leg（2,4,6…）回撤不破前一推动 leg 的起点。

    3 浪时即 ZigZag3 的「b 不破 a 起点」。
    """
    return all(leg.right_price > legs[index - 1].left_price
               for index, leg in enumerate(legs) if index % 2 == 1)


def _no_overlap(legs):
    """回调 leg（4,6,8…）不回到两条 leg 之前的推动 leg 终点之下。

    1 起编号：第 j 条 leg 的终点高于第 j-3 条 leg 的终点，j 取偶数；
    5 浪时即「4 浪终点高于 1 浪终点」。
    """
    return all(legs[index].right_price > legs[index - 3].right_price
               for index in range(3, len(legs), 2))


def _shrinking_same_direction(legs):
    """同向 leg 逐段收缩：第 3 短于第 1、第 5 短于第 3……（3 浪时即 c 短于 a）。"""
    return all(legs[index].length < legs[index - 2].length
               for index in range(2, len(legs), 2))


def _diagonal_overlap(legs):
    """楔形特征：回调浪与前一条推动浪的价格区间重叠。

    5 浪以上看「回调 leg 回到两条 leg 之前的推动 leg 终点之内」；
    只有 3 浪时没有 4 浪，改看「b 越过 a 起点」。
    """
    if len(legs) == 3:
        return legs[1].right_price < legs[0].left_price
    return any(legs[index].right_price <= legs[index - 3].right_price
               for index in range(3, len(legs), 2))


def _deep_retrace(legs):
    """楔形特征：回调 leg 深度回撤前一条推动 leg（至少 38.2%）。"""
    return all(legs[index].length >= 0.382 * legs[index - 1].length
               for index in range(1, len(legs), 2))


def _connector_between(legs, index):
    """连接浪：幅度同时小于左右两条 leg，即复合调整里的 x 浪。"""
    if index <= 0 or index >= len(legs) - 1:
        return False
    return (legs[index].length < legs[index - 1].length
            and legs[index].length < legs[index + 1].length)


def _sideways(legs):
    """复合调整整体横向：净位移不超过同向 leg 幅度之和的一半。"""
    travel = sum(leg.length for leg in legs[::2])
    return travel > 0 and abs(sum(leg.net for leg in legs)) <= 0.5 * travel


def _progress_ratios(legs):
    """相邻两个推动 leg 的长度比（3 浪时即 c/a）。"""
    values = []
    for index in range(2, len(legs), 2):
        previous = legs[index - 2].length
        values.append(legs[index].length / previous if previous > 0 else 0.0)
    return values


def _retrace_ratios(legs):
    """每个调整 leg 回撤其前一推动 leg 的长度比（3 浪时即 b/a）。"""
    values = []
    for index in range(1, len(legs), 2):
        impulse = legs[index - 1].length
        values.append(legs[index].length / impulse if impulse > 0 else 0.0)
    return values


def _same_direction_time_ratios(legs):
    """相邻同向 leg 的时长比（3 浪时即 c/a 的时长比）。"""
    values = []
    for index in range(2, len(legs), 2):
        previous = legs[index - 2].duration
        values.append(legs[index].duration / previous if previous > 0 else 0.0)
    return values


def _select(waves, legs):
    """把规则的 waves 选择器解析成本次调用要传的参数。

    规则拿到的是 Leg（一层压平后的折线）：几何比较统一、镜像也只在这里做，
    需要看子浪内部结构（嵌套层数、内部形态）时读 leg.wave。

    选择器可以是：
    - 元组/列表：固定 1 起序号，如 (1, 2)；
    - 空：() 表示整条 leg 序列，规则函数直接收到 legs；
    - 字符串：'first' / 'last' / 'first+N' / 'last-N' 取单个 leg，
              'impulse' / 'correction' 取全部同向 leg（1,3,5… / 2,4,6…）；
    - 可调用：lambda legs: [...]，返回 leg 对象或 1 起序号，用于任意灵活选取。
    """
    if callable(waves):
        picked = waves(legs)
    elif isinstance(waves, str):
        if waves == "impulse":
            picked = legs[::2]
        elif waves == "correction":
            picked = legs[1::2]
        elif waves == "first":
            picked = [legs[0]]
        elif waves == "last":
            picked = [legs[-1]]
        elif waves.startswith("first+"):
            picked = [legs[int(waves[6:])]]
        elif waves.startswith("last-"):
            picked = [legs[-1 - int(waves[5:])]]
        else:
            raise ValueError(f"无法解析的 waves 选择器: {waves!r}")
    elif waves:
        picked = [legs[index - 1] for index in waves]
    else:
        return [legs]
    return [leg if isinstance(leg, Leg) else legs[leg - 1] for leg in picked]


def _merge(rules):
    """同名规则后者覆盖前者：子类只要用同名声明就能重写父类的规则。"""
    merged = {}
    for rule in rules:
        merged[rule.name] = rule
    return list(merged.values())


def _subdivides_corrective(leg):
    """该 leg 对应的子浪若已展开出内部结构，就不能是推动结构。

    失败的第 5 浪常常是一段调整结构而不是推动的 5 小浪。MonoWave（layer=1）
    在本周期只有两个枢轴，看不出内部形态，按“尚未展开”放过；
    一旦子浪嵌套出下级结构（layer≥2），就要求它能命中某个波型、且命中的波型里没有推动浪
    （通用锯齿 category=both，对单向折线也成立，所以只按“是否命中推动浪”排除）。
    """
    wave = leg.wave
    if wave is None or wave.layer < 2:
        return True
    # 与 evaluate 一致：以第一条 leg 的方向为准取反，保证规则里的 a 浪总是向上
    legs = list(wave.child_legs)
    if wave.child_legs[0].net < 0:
        legs = [leg.mirrored() for leg in legs]
    matched = impulse = False
    for pattern in REGISTRY.values():
        # fractal 是“任何折线都成立”的兜底模板，不参与形态判断
        if pattern.name == "fractal" or not pattern.matches(wave):
            continue
        if not all(rule.fn(*_select(rule.waves, legs)) for rule in pattern.hard_rules()):
            continue
        matched = True
        impulse = impulse or pattern.category == "impulse"
    return matched and not impulse


class WavePattern:
    """波型模板基类。只声明上涨形态，下跌由 evaluate() 镜像 leg 价格后自动适用。

    体系分三层，按「需要多少条 leg」区分：
    - WavePattern      ：基类，只提供匹配/打分/继承链机制，不直接参与识别；
    - MonoWavePattern  ：单腿波型，一条 leg 就是一个完整的 MonoWave，无内部结构可校验；
    - FractalPattern   ：分形波型，≥3 条 leg 组成的折线，所有艾略特形态都在它之下。

WavePattern        基类：只留 name/category/is_elliot/leg_count/min_legs/extends + matches/evaluate
├── MonoWavePattern   leg_count=1, min_legs=1, soft()=[]      ← 新增，单腿没有相邻 leg 可比较
└── FractalPattern    leg_count=None, min_legs=3, soft() 保留 leg_not_tiny
    ├── ZigZagN → ZigZag3 / ImpulseN → Impulse5 → TruncatedFifth5
    ├── Flat3 / ExpandedFlat3
    ├── ContractingTriangle5 / ExpandingTriangle5
    └── EndingDiagonal5 → LeadingDiagonal5
    
    规则分两层：
    - hard：与波型无关的结构条件（相邻 leg 反向交替、leg 数为奇数、
      首尾 leg 与波浪同向）已由 matches() 统一校验，各波型只需追加自己的形态规则；
    - soft：FractalPattern 的 leg 级基础规则是相邻 leg 幅度不应相差过大，
      各波型在 super().soft() 之上追加。

    extends 记录“更通用的同族波型”，形成 通用 → 具体 的继承链（如 fractal → zigzag_n → zigzag）。
    同一结构往往同时满足通用波型和特化版本，识别时只要更具体的那个命中，
    通用版本就让位（见 most_specific），避免一条结构出多条候选。

    子类想改写父类某条规则，只需在 hard()/soft() 里用同名再声明一次，
    hard_rules()/soft_rules() 会按名字做“后者覆盖”（见 _merge），不必手动删改父类。
    """

    name = "base"
    label = ""                    # 中文名，供数据库/界面展示
    category = "both"             # impulse | corrective | both（默认 both = 推动/调整都适用）
    is_elliot = False
    leg_count = None              # None 表示任意奇数浪
    min_legs = 1                  # 最少浪数：MonoWave 是 1 条，分形至少 3 条
    extends = ""                  # 直接上级（更通用的波型名），空表示没有上级
    description = ""

    def hard(self):
        return []

    def soft(self):
        return []

    def matches(self, wave):
        """波型只按“压平后的 leg 序列”校验。

        与波型无关的结构条件在这里统一校验（所有波浪都必须满足）：
        相邻 leg 反向交替、leg 数为奇数、首尾 leg 与波浪同向
        （首尾同向是“奇数 + 交替”的推论）；波型再追加自己的浪数要求。
        """
        legs = wave.child_legs

        #leg_count有定义，则必须针对该数量的浪
        if self.leg_count is not None and self.leg_count != wave.leg_count:
            return False

        #浪数不少于 min_legs（MonoWave 为 1、分形为 3）且为奇数
        if wave.leg_count < self.min_legs or wave.leg_count % 2 == 0:
            return False

        #相邻 leg 必须反向交替
        return all(legs[i].net * legs[i - 1].net < 0 for i in range(1, len(legs)))

    def hard_rules(self):
        """hard 规则的最终形态：同名后者覆盖前者。"""
        return _merge(self.hard())

    def soft_rules(self):
        """soft 规则的最终形态：同名后者覆盖前者。"""
        return _merge(self.soft())

    def rules(self):
        '''合并 hard_rules 和 soft_rules'''
        return self.hard_rules() + self.soft_rules()

    def descriptor(self):
        def waves_text(waves):
            if callable(waves):
                return "callable"
            if isinstance(waves, str):
                return waves
            return list(waves)

        def dump(items):
            return [{"name": r.name, "waves": waves_text(r.waves), "message": r.message,
                     "weight": r.weight} for r in items]
        return {"name": self.name, "label": self.label, "category": self.category,
                "is_elliot": self.is_elliot, "leg_count": self.leg_count,
                "extends": self.extends,
                "hard_rules": dump(self.hard_rules()), "soft_rules": dump(self.soft_rules()),
                "description": self.description}


# --------------------------------------------------------------------------- 波浪


def labels_for(category, legs):
    """推动浪用数字 123456789，调整浪用字母 abcdefg。"""
    if category == "impulse":
        return [str(i) for i in range(1, legs + 1)]
    return [LETTERS[i % len(LETTERS)] for i in range(legs)]


def _affinity(ratios, tolerance=None):
    """比例组合与目标序列的贴合度均值；省略 tolerance 时取 ratio_tolerance()。"""
    if tolerance is None:
        tolerance = ratio_tolerance()
    if not ratios:
        return 0.0
    return float(np.mean([_near(ratio, FIBONACCI, tolerance) for ratio in ratios]))


def _evenness(legs):
    """leg 幅度均匀度：最长与最短之比越接近 1 越高（0~1）。

    只适用于「各浪幅度应当相当」的波型（平台型调整）。它不能做全局维度：
    推动浪本应 3 浪最长，三角形逐浪收缩/放大，复合调整中间的 x 浪必然更小，
    对它们算均匀度等于反向打分。所以这个口径由具体波型自己声明。
    """
    lengths = [leg.length for leg in legs if leg.length > 0]
    if len(lengths) < 2:
        return 1.0
    return float(math.exp(-abs(math.log(max(lengths) / min(lengths))) / 2.0))


class Wave:
    """波浪原型：MonoWave / PolyWave / MultiWave 的共同基类。

    三者平级继承本类，不做链式继承；子类只负责“子浪是什么类型”和各自的合法性校验。
    几何区间、方向、层级、leg 视图、比例评分与波型匹配都在这里统一实现。

    Wave 不继承 Leg：波浪是结构，leg 是它在上级波浪中的折线投影。
    二者只是“有同一个区间”，语义不同（同一波浪在不同上级里则是不同的 leg，
    标签与序号也不同），所以用组合（`Wave.parent_leg` / `Wave.child_legs`）而不是继承。
    """

    kind = "wave"

    def __init__(self, subwaves=(), cfg=None, category="corrective", degree=1, label=""):
        self.subwaves = tuple(subwaves)
        self.subwave_count = len(self.subwaves)
        self.cfg = cfg or {}
        self.category = category
        # degree 是波浪级别（Subminuette/Primary/Grand Supercycle 一类），用周期层级近似；
        # 结构嵌套层级见 layer，不要混用
        self.degree = degree
        self.label = label

        # 端点：有子浪取子浪首尾；MonoWave 在调用本方法前已写好 _start_*/_end_*
        first = self.subwaves[0] if self.subwaves else None
        last = self.subwaves[-1] if self.subwaves else None
        self.start_pivot_id = first.start_pivot_id if first else self._start_pivot_id
        self.end_pivot_id = last.end_pivot_id if last else self._end_pivot_id
        self.start_time = first.start_time if first else self._start_time
        self.end_time = last.end_time if last else self._end_time
        self.start_price = first.start_price if first else self._start_price
        self.end_price = last.end_price if last else self._end_price
        self.start_kind = first.start_kind if first else self._start_kind
        self.end_kind = last.end_kind if last else self._end_kind

        # 以下派生量在构造时一次算好：subwaves 建成后不再变化，无需每次访问重算
        self.net = self.end_price - self.start_price
        self.length = abs(self.net)
        self.duration = float((self.end_time - self.start_time).total_seconds())
        # 自己作为上级波浪的一条 leg
        self.parent_leg = Leg(self.start_pivot_id, self.end_pivot_id, self.start_time,
                              self.end_time, self.start_price, self.end_price,
                              label=self.label, left_kind=self.start_kind,
                              right_kind=self.end_kind, wave=self)
        self.child_legs = self._build_child_legs()
        self.leg_count = len(self.child_legs)
        self.layer = 1 + max((sub.layer for sub in self.subwaves), default=0)
        self.direction = self._direction()

        #价格net比例，时长比例，数组，每个元素为该波浪与前一个波浪的比例，用于计算波浪的得分
        self.price_ratios = self._ratios("length")
        self.duration_ratios = self._ratios("duration")

        # 价格、时长两个比例各自的贴合度，统一走 config 的口径；时间关系比价格关系松
        self.price_score = _affinity(self.price_ratios, ratio_tolerance())
        self.duration_score = _affinity(self.duration_ratios, time_tolerance())

        # 签名：起止枢轴 ID 之间用 | 分隔（MultiWave 再用 + 拼接子浪），与 pattern 一起唯一
        self.signature = f"{self.start_pivot_id}|{self.end_pivot_id}"

    # ---- 构造期的派生量 ---------------------------------------------------

    def _build_child_legs(self):
        """下级分形压平成一层 leg：每条 subwave 恰好对应一条 leg。

        与 subwaves 的差别是“视角”：这里每条子浪只暴露起止点，
        不管它内部是 1 层（MonoWave）还是多层（MultiWave）。
        MonoWave 没有子浪，它的 child_legs 就是自身那一条 leg。
        """
        if not self.subwaves:
            return (self.parent_leg,)
        tokens = labels_for(self.category, len(self.subwaves))
        return tuple(
            Leg(sub.start_pivot_id, sub.end_pivot_id, sub.start_time, sub.end_time,
                sub.start_price, sub.end_price,
                label=sub.label or (tokens[index - 1] if index <= len(tokens) else ""),
                index=index, left_kind=sub.start_kind, right_kind=sub.end_kind,
                wave=sub)
            for index, sub in enumerate(self.subwaves, 1))

    def _direction(self):
        """方向取首浪方向（推动浪的驱动方向，也是调整浪 a 浪的方向）。

        净变化只在横向判定时使用：艾略特形态里首浪方向与净变化方向一致，
        若二者矛盾，说明 b 浪过度回撤、结构本身不成立，交给规则去淘汰。
        """
        legs = self.child_legs
        average = float(np.mean([leg.length for leg in legs]))
        if average <= 0:
            return "flat"
        if abs(self.net) <= float(self.cfg.get("flat_ratio", 0.1)) * average:
            return "flat"
        return legs[0].direction

    def _ratios(self, attr):
        """相邻 leg 的比例组合（price 用 length，时长用 duration）。

        上一腿为 0 时记 0，避免除零并保持与 price_ratios 一一对应。
        """
        values = []
        for index in range(1, len(self.child_legs)):
            previous = getattr(self.child_legs[index - 1], attr)
            current = getattr(self.child_legs[index], attr)
            values.append(current / previous if previous > 0 else 0.0)
        return values

    # ---- 结构视图 ---------------------------------------------------------

    def pivots(self):
        """端点序列：首条 leg 的 left + 每条 leg 的 right，供 wave_pivot 落库。"""
        points = self.child_legs[0].pivots()[:1]
        for leg in self.child_legs:
            points.append(leg.pivots()[1])
        return points

    # ---- 波型匹配 ---------------------------------------------------------

    def evaluate(self, pattern):
        """硬规则剪枝 + 软规则打分；违反硬规则返回 None。
        pattern： 波型对象

        return 不通过就None，通过就返回一个map结构结果
        """
        if not pattern.matches(self):
            return None
        # 以第一条 leg 的方向为准取反，保证规则里的 a 浪总是向上
        # （不能按 direction 判断：整条波浪净变化小被判成 flat 时，首浪仍可能是下跌）
        legs = list(self.child_legs)
        if self.child_legs[0].net < 0:
            legs = [leg.mirrored() for leg in legs]
            
        for rule in pattern.hard_rules():
            if not rule.fn(*_select(rule.waves, legs)):
                return None
        soft_rules = pattern.soft_rules()
        rule_score = None
        if soft_rules:
            total = weight = 0.0
            for rule in soft_rules:
                args = _select(rule.waves, legs)
                total += rule.weight * float(rule.fn(*args))
                weight += rule.weight
            rule_score = total / weight if weight else None
        # 只保留三个真有区分度的维度：
        # - coverage 由 tile 的构造保证恒为 1，只是给所有人加个常数；
        # - structure 里的「枢轴是否真极值」是 leg 交替的推论，恒为 1；
        #   均匀度对推动浪/三角形/复合调整是反向指标，已下放到具体波型（见 _evenness）。
        parts = {
            "price": self.price_score,
            "duration": self.duration_score,
            "rule": rule_score,
        }
        weights = self.cfg.get("weights", {})
        available = {k: v for k, v in parts.items() if v is not None and k in weights}
        if not available:
            return None
        score = sum(weights[k] * v for k, v in available.items()) / sum(weights[k] for k in available)
        return {
            "pattern": pattern.name,
            "price_score": self.price_score,
            "duration_score": self.duration_score,
            "rule_score": rule_score,
            "score": float(np.clip(score, 0.0, 1.0)),
        }

    def best_pattern(self, names):
        """在给定波型里选硬规则通过的波型列表，按得分排序。

        首次计算默认分形时，会识别fractial波型是否符合规则。
        切分时，会根据规则判断是否符合波型，不符合则跳过。
        组装好波浪后，会根据所有规则判断波型，排序所有符合的波型，哪种更好。

        return: 波型列表，每个波型包含 pattern, price_score, duration_score, rule_score, score
        """

        results = []
        for name in names:
            pattern = REGISTRY.get(name)
            if pattern is None:
                continue

            #不通过就None，通过就返回一个map结构结果
            metrics = self.evaluate(pattern)
            if metrics is not None:
                results.append(metrics)
        
        #排序，高分在前
        results.sort(key=lambda item: item["score"], reverse=True)
        return results


class MonoWave(Wave):
    """最小的一根浪：只有 left/right 两个枢轴点，子浪为 0，layer = 1。

    MonoWave 与 Leg 的差别：MonoWave 是波浪（可带波型、可参与组合），
    Leg 只是它在上级波浪里的一条折线；两者区间相同但不是同一个概念。
    """

    kind = "mono"

    def __init__(self, start_pivot_id, end_pivot_id, start_time, end_time,
                 start_price, end_price, label="", degree=1,
                 start_kind="", end_kind="", cfg=None):
        # 先写端点，基类构造时据此计算几何与派生量
        self._start_pivot_id = start_pivot_id
        self._end_pivot_id = end_pivot_id
        self._start_time = pd.Timestamp(start_time)
        self._end_time = pd.Timestamp(end_time)
        self._start_price = float(start_price)
        self._end_price = float(end_price)
        self._start_kind = start_kind
        self._end_kind = end_kind
        super().__init__((), cfg, category="both", degree=degree, label=label)

    def mirrored(self):
        """价格取反：下跌波浪借上涨形态的规则来评估。"""
        return MonoWave(self.start_pivot_id, self.end_pivot_id, self.start_time, self.end_time,
                        -self.start_price, -self.end_price, self.label, self.degree,
                        self.start_kind, self.end_kind, self.cfg)


class PolyWave(Wave):
    """由奇数个 MonoWave 组成的波浪。

    NeoWave 定义：PolyWave 的子浪只能是 MonoWave，不能嵌套 PolyWave / MultiWave；
    需要组合更复杂的结构时用 MultiWave。
    """

    kind = "poly"

    def __init__(self, subwaves, cfg, category="corrective", degree=1):
        subwaves = tuple(subwaves)
        if len(subwaves) < 3 or len(subwaves) % 2 == 0:
            raise ValueError(f"PolyWave 需要奇数个且不少于 3 个 MonoWave，收到 {len(subwaves)} 个")
        if any(not isinstance(sub, MonoWave) for sub in subwaves):
            raise TypeError("PolyWave 的子浪只能是 MonoWave，更复杂的组合请用 MultiWave")
        super().__init__(subwaves, cfg, category=category, degree=degree)

    @classmethod
    def from_points(cls, points, cfg, category="corrective", degree=1):
        """由一组交替枢轴点构建：相邻两个枢轴点之间就是一条 MonoWave。"""
        tokens = labels_for(category, len(points) - 1)
        subwaves = []
        for index in range(len(points) - 1):
            left, right = points[index], points[index + 1]
            subwaves.append(MonoWave(
                left["id"], right["id"], left["time"], right["time"],
                float(left["price"]), float(right["price"]),
                label=tokens[index] if index < len(tokens) else "",
                degree=degree,
                start_kind=left.get("kind", ""), end_kind=right.get("kind", ""), cfg=cfg))
        return cls(subwaves, cfg, category=category, degree=degree)


class MultiWave(Wave):
    """由奇数个 Wave 组成的波浪。

    子浪可以是 MonoWave / PolyWave / MultiWave 任意一种，因此能表达 W-x-Y 这类
    连接结构（中间的 x 也可以是最小的一根 MonoWave）。
    """

    kind = "multi"

    def __init__(self, subwaves, cfg, category="corrective", degree=None):
        subwaves = tuple(subwaves)
        if len(subwaves) < 3 or len(subwaves) % 2 == 0:
            raise ValueError(f"MultiWave 需要奇数个且不少于 3 个子浪，收到 {len(subwaves)} 个")
        for left, right in zip(subwaves, subwaves[1:]):
            if right.start_pivot_id != left.end_pivot_id:
                raise ValueError("MultiWave 的子浪必须首尾相接（后一浪起点 = 前一浪终点）")
        super().__init__(subwaves, cfg, category=category,
                         degree=degree if degree is not None
                         else max(sub.degree for sub in subwaves))
        # 子浪签名拼接：同端点的不同嵌套方式必须能区分开
        self.signature = "+".join(sub.signature for sub in self.subwaves)


# --------------------------------------------------------------------------- 继承链


def ancestors(name):
    """沿 extends 向上追溯同族波型，从最近到最远（不含自身）。"""
    chain = []
    pattern = REGISTRY.get(name)
    while pattern is not None and pattern.extends:
        chain.append(pattern.extends)
        pattern = REGISTRY.get(pattern.extends)
    return chain


def most_specific(names):
    """同族波型里只保留最具体的那个：祖先命中时给后代让位。

    同一结构往往同时满足通用波型和它的特化版本（zigzag_n → zigzag、impulse_n → impulse），
    保留特化版本即可，避免一条结构产出多条候选。
    """
    names = list(dict.fromkeys(names))
    return [name for name in names
            if not any(name in ancestors(other) for other in names if other != name)]


def pattern_descriptors():
    return [pattern.descriptor() for pattern in REGISTRY.values()]
