"""波浪模型（WavePattern）包：一个模型一个文件，启动时按目录自动发现。

分层（参考 NeoWave 的对象划分）：
- Wave      ：波浪原型（抽象基类），提供几何区间、层级、复杂度与波型匹配入口。
- MonoWave  ：最小的一根浪，两个枢轴点，子浪为 0。
- PolyWave  ：由奇数个**只能是 MonoWave** 的子浪组成（NeoWave 定义）。
- MultiWave ：由奇数个子浪组成，子浪可以是 MonoWave / PolyWave / MultiWave 任意一种，
              因此可以表达 W-x-Y 这类连接结构（中间的 x 也可以是一根 MonoWave）。

三者平级继承 Wave，不做链式继承：MonoWave 是原子，PolyWave/MultiWave 是组合，
“组合是一种原子”不成立，子类会破坏父类契约。

leg 与 subwave 是两个概念：
- subwave 是 leg 的下级分形，可以是 MonoWave / PolyWave / MultiWave；
- leg 是 subwave 的上级单一折线，只由 left/right 两个枢轴点构成。
所以 5 个子浪的 MultiWave，在它的上级波浪里也只是一条 leg；
`Wave.child_legs` 是“下级分形压平成一层 leg”的视角，
`Wave.parent_leg` 是“自己作为上级一条 leg”的视角。

degree 与 layer 也要分开：
- degree 是波浪级别（Subminuette / Primary / Grand Supercycle 这类），本工具用周期层级近似；
- layer 是结构嵌套层级：MonoWave=1、PolyWave=2、MultiWave 按最深子浪 +1。

WaveRule：单条规则，severity = hard（二值剪枝，违反即死）/ soft（连续打分 0~1）。
WavePattern：一组规则的集合，即一个波型模板。

只声明上涨形态：评估下跌波浪前把每条 leg 的价格取反，
因此“下跌方向的模型自动转换”不需要重复写一份规则，只是同一套规则作用在镜像价格上。

目录结构：
- `../pattern.py`：引擎（Leg / WaveRule / WavePattern / Wave / MonoWave / PolyWave / MultiWave
                  与规则辅助函数），不含任何具体波型；
- 本目录 `*.py` ：一个文件一个波型，文件名即波型名；子类从父波型所在的文件 import
                  （如 zigzag_3 里 `from .zigzag_n import ZigZagN`）。

发现规则（import 本包时执行一次）：
1. 遍历本目录 *.py 逐个 import，跳过 `__init__.py`；
   任何异常都被捕获，记下文件名与原因，不中断其它模型；
2. 模块里 `__module__` 等于该模块名的 WavePattern 子类自动注册，key 取类属性 name，
   无需在文件里手工 register；
3. 同名波型只保留先加载的那个，后加载的文件记为失败并给出原因。

对外接口：
- PATTERNS     ：名字 -> 波型实例（就是 pattern.REGISTRY 本体，发现过程直接写进去）；
- check_config ：把已加载的波型与 config.waves.patterns 对比，双向报告差异；
- 其余名字是引擎的再导出，detect / wave / wavetools 只依赖本包。
"""

import importlib
import logging
from pathlib import Path

from pattern import (FIBONACCI, LETTERS, REGISTRY, Leg, MultiWave, MonoWave, PolyWave, Wave,
                     WavePattern, WaveRule, ancestors, configure, hard, labels_for, most_specific,
                     pattern_descriptors, ratio_tolerance, soft, time_tolerance, _band, _evenness,
                     _near, _select)

logger = logging.getLogger("wave.patterns")

MODEL_DIR = Path(__file__).resolve().parent

# 目录里不是波型的文件：包入口本身（引擎在上一级 pattern.py，不在本目录）
RESERVED = {"__init__"}

# 内部模板：mono 是最细粒度切分的打分口径，fractal 是每个窗口必存的默认分形基线，
# 两者按设计就不进 config.patterns，因此不算“已加载但没配置”
IMPLICIT = {"mono", "fractal"}

# 自动发现的结果：与 pattern.REGISTRY 是同一个 dict，波型实例按 name 存放
PATTERNS = REGISTRY

# 未能加载的模型文件：文件名（不含 .py）-> 原因
FAILURES = {}


def _register(module, stem):
    """把模块内定义的 WavePattern 子类实例注册进 PATTERNS。"""
    classes = [value for value in vars(module).values()
               if isinstance(value, type) and issubclass(value, WavePattern)
               and value is not WavePattern and value.__module__ == module.__name__]
    if not classes:
        FAILURES[stem] = "文件里没有定义 WavePattern 子类"
        return
    for cls in classes:
        pattern = cls()
        if pattern.name in PATTERNS:
            FAILURES[stem] = f"波型名 {pattern.name} 已被更早加载的模型文件占用，本文件被忽略"
            continue
        PATTERNS[pattern.name] = pattern


def _discover():
    """按文件名逐个 import 同目录的波型文件；单个文件失败只记录原因，不影响其它模型。"""
    for path in sorted(MODEL_DIR.glob("*.py")):
        stem = path.stem
        if stem in RESERVED or stem.startswith("_"):
            continue
        try:
            module = importlib.import_module(f"{__name__}.{stem}")
        except Exception as exc:  # noqa: BLE001 - 任何导入错误都要转成可读原因继续跑
            FAILURES[stem] = f"{type(exc).__name__}: {exc}"
            continue
        _register(module, stem)


_discover()

# 波型类按类名再导出一层，外部（如调试或扩展）可以直接用 pt.ZigZagN 这类名字
for _pattern in PATTERNS.values():
    globals()[type(_pattern).__name__] = type(_pattern)


def check_config(names):
    """把已加载的波型与 config.waves.patterns 对比并告警。

    - 配置了但没有可加载的波型：给出原因（文件不存在 / 加载失败 / 文件里没有波型）；
    - 加载了但没有配置：本轮识别不会用到它。
    同时报告本次目录发现的结果（加载了哪些、哪些文件失败了）。

    names：config["waves"]["patterns"]，要参与识别的波型名列表
    return: 本次对比的明细，供调用方记录或断言
    """
    configured = list(dict.fromkeys(names or []))
    logger.info("波型目录 %s：加载 %d 个（%s）", MODEL_DIR, len(PATTERNS),
                "、".join(sorted(PATTERNS)) or "无")
    for stem in sorted(FAILURES):
        logger.warning("波型文件 %s.py 未能加载：%s", stem, FAILURES[stem])

    missing = [name for name in configured if name not in PATTERNS]
    for name in missing:
        reason = FAILURES.get(name)
        if reason is None:
            reason = (f"{name}.py 里没有定义可注册的波型"
                      if (MODEL_DIR / f"{name}.py").exists()
                      else f"没有 {name}.py 这个模型文件")
        logger.warning("waves.patterns 配置了 %s，但没有可用的波型：%s", name, reason)

    unconfigured = sorted(set(PATTERNS) - set(configured) - IMPLICIT)
    if unconfigured:
        logger.warning("以下波型已加载但没有配置到 waves.patterns，本轮不参与识别：%s",
                       "、".join(unconfigured))
    return {"loaded": sorted(PATTERNS), "failed": dict(FAILURES),
            "missing": missing, "unconfigured": unconfigured}
