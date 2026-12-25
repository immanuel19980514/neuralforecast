"""fractal：最通用的分形波型，≥3 条 leg 的折线本身，不做形态约束。"""

from pattern import WavePattern, _band, soft


class FractalPattern(WavePattern):
    """分形波型：≥3 条 leg 组成的折线，所有艾略特形态都继承它。

    只要求奇数条且不少于 3 条 leg，不套任何形态规则，即默认分形模板。
    """

    name = "fractal"
    label = "分形"
    category = "both"
    is_elliot = False
    leg_count = None
    min_legs = 3
    description = "最通用的分形波型：父浪 leg 内本周期枢轴形成的折线本身，非艾略特波型。"

    def soft(self):
        return [
            soft("leg_not_tiny", (1, 2),
                 lambda w1, w2: _band(min(w1.length, w2.length) / max(w1.length, w2.length),
                                      0.2, 1.0),
                 "相邻 leg 幅度相差过大"),
        ]
