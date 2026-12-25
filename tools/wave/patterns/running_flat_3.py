"""running_flat_3：奔走型平台（b 浪新高、c 浪不破 a 起点）。"""

from pattern import _near, hard, soft
from .fractal import FractalPattern


class RunningFlat3(FractalPattern):
    """奔走型平台：b 越过 a 终点创新高，c 不破 a 起点，整体仍沿原方向推进。"""

    name = "running_flat_3"
    label = "奔走型平台"
    category = "corrective"
    extends = "fractal"
    is_elliot = True
    leg_count = 3
    description = "奔走型平台：b 浪越过 a 浪终点，c 浪终点不破 a 浪起点，整体仍在原方向推进。"

    def hard(self):
        return super().hard() + [
            hard("b_beyond_a_end", (1, 2),
                 lambda a, b: b.right_price > a.right_price, "b 浪没有越过 a 浪终点"),
            hard("c_above_a_start", (1, 3),
                 lambda a, c: c.right_price > a.left_price, "c 浪跌破了 a 浪起点"),
        ]

    def soft(self):
        return super().soft() + [
            soft("b_vs_a", (1, 2),
                 lambda a, b: _near(b.length / a.length, (1.0, 1.05, 1.272)),
                 "b 与 a 长度比偏离 1.0/1.272", 1.0),
            soft("c_vs_a", (1, 3),
                 lambda a, c: _near(c.length / a.length, (0.382, 0.5, 0.618)),
                 "c 与 a 长度比偏离 0.382/0.618", 0.9),
        ]
