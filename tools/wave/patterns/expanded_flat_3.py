"""expanded_flat_3：扩张平台。"""

from pattern import _near, hard, soft
from .fractal import FractalPattern


class ExpandedFlat3(FractalPattern):
    """扩张平台：b 越过 a 起点（回撤超过 100%），c 越过 a 终点。"""

    name = "expanded_flat_3"
    label = "扩张平台"
    category = "corrective"
    extends = "fractal"
    is_elliot = True
    leg_count = 3
    description = "扩张平台：b 浪越过 a 浪起点，c 浪越过 a 浪终点，b、c 都比 a 长。"

    def hard(self):
        return super().hard() + [
            hard("b_beyond_a_start", (1, 2),
                 lambda a, b: b.right_price < a.left_price, "b 浪没有越过 a 浪起点"),
            hard("c_beyond_a_end", (1, 3),
                 lambda a, c: c.right_price > a.right_price, "c 浪没有越过 a 浪终点"),
        ]

    def soft(self):
        return super().soft() + [
            soft("b_vs_a", (1, 2), lambda a, b: _near(b.length / a.length, (1.272, 1.382)),
                 "b 与 a 长度比偏离 1.272/1.382", 1.1),
            soft("c_vs_a", (1, 3), lambda a, c: _near(c.length / a.length, (1.618, 2.618)),
                 "c 与 a 长度比偏离 1.618/2.618", 0.9),
        ]
