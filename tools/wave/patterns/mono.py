"""mono：单腿波型，一条 leg 就是一个完整的 MonoWave。"""

from pattern import WavePattern


class MonoWavePattern(WavePattern):
    """单腿波型：一条 leg 就是一个完整的 MonoWave。

    MonoWave 是原子，没有内部结构，也没有相邻 leg 可以比较幅度，
    因此既没有 hard 规则也没有 soft 规则——它只负责让“最细粒度切分”也有确定的得分口径，
    与其它波型走同一套 evaluate()，切分方案才能按段累加分数。
    """

    name = "mono"
    label = "单腿"
    category = "both"
    is_elliot = False
    leg_count = 1
    min_legs = 1
    description = "单腿波型：一条 leg 构成的 MonoWave，不含内部结构，仅用于最细粒度切分打分。"
