"""ending_diagonal_5：终结楔形。"""

from pattern import _near, hard, soft
from .fractal import FractalPattern


class EndingDiagonal5(FractalPattern):
    """终结楔形：4 浪与 1 浪重叠，且逐段收缩。"""

    name = "ending_diagonal_5"
    label = "终结楔形"
    extends = "fractal"
    category = "impulse"
    is_elliot = True
    leg_count = 5
    description = "终结楔形：4 浪与 1 浪重叠、3 与 5 逐段收缩。"

    def hard(self):
        return super().hard() + [
            hard("w4_overlap_w1", (1, 4),
                 lambda w1, w4: w4.right_price < w1.right_price, "4 浪没有与 1 浪重叠"),
            hard("shrinking", (1, 3, 5),
                 lambda w1, w3, w5: w1.length > w3.length and w5.length < w3.length,
                 "3/5 浪没有逐段收缩"),
        ]

    def soft(self):
        return super().soft() + [
            soft("w3_vs_w1", (1, 3), lambda w1, w3: _near(w3.length / w1.length, (0.618, 0.786)),
                 "3 与 1 长度比偏离 0.618/0.786", 1.0),
            soft("w5_vs_w3", (3, 5), lambda w3, w5: _near(w5.length / w3.length, (0.618, 0.786)),
                 "5 与 3 长度比偏离 0.618/0.786", 1.0),
        ]
