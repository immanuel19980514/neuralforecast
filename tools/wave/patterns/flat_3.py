"""flat_3：平台型调整。"""

from pattern import _evenness, _near, hard, soft, time_tolerance
from .fractal import FractalPattern


class Flat3(FractalPattern):
    """平台型调整：b 几乎收复 a，c 回到 a 终点附近。"""

    name = "flat_3"
    label = "平台型调整"
    category = "corrective"
    extends = "fractal"
    is_elliot = True
    leg_count = 3
    description = "平台型调整：b 浪回撤 ≥ 90% a 浪，c 浪终点回到 a 浪终点附近。"

    def hard(self):
        return super().hard() + [
            hard("b_deep_retrace", (1, 2),
                 lambda a, b: b.right_price >= a.left_price + 0.9 * a.length,
                 "b 浪回撤不足 a 浪的 90%，不是平台型"),
            hard("c_back_near_a", (1, 3),
                 lambda a, c: abs(c.right_price - a.right_price) <= 0.2 * a.length,
                 "c 浪终点偏离 a 浪终点超过 20%"),
        ]

    def soft(self):
        return super().soft() + [
            soft("b_vs_a", (1, 2), lambda a, b: _near(b.length / a.length, (1.0, 1.05)),
                 "b 与 a 长度比偏离 1.0", 1.0),
            soft("c_vs_a", (1, 3), lambda a, c: _near(c.length / a.length, (1.0, 0.9, 1.1)),
                 "c 与 a 长度比偏离 1.0", 0.9),
            soft("time_b_a", (1, 2),
                 lambda a, b: _near(b.duration / a.duration, (1.0, 0.618), time_tolerance()),
                 "b 与 a 时长比偏离 1.0", 0.5),
            # 平台型调整的三条 leg 幅度应当相当，这是它区别于锯齿的地方（锯齿的 c 可以远长于 a）
            soft("leg_evenness", (), _evenness,
                 "三条 leg 幅度相差过大，不像平台型", 0.8),
        ]
