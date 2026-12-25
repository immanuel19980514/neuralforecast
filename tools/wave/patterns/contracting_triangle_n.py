"""contracting_triangle_n：任意奇数 ≥3 浪的收敛三角形。"""

from pattern import _mean_near, hard, soft
from .fractal import FractalPattern


class ContractingTriangleN(FractalPattern):
    """n 浪收敛三角形：后面每一条 leg 都比前一条短（逐浪收缩）。

    contracting_triangle_5 继承它，只把浪数固定成 5，规则完全一致。
    """

    name = "contracting_triangle_n"
    label = "收敛三角形N"
    category = "corrective"
    extends = "fractal"
    is_elliot = False
    leg_count = None
    min_legs = 3
    description = "任意奇数 ≥3 浪的收敛三角形：每一条 leg 都比前一条更短。"

    def hard(self):
        return super().hard() + [
            hard("shrinking", (),
                 lambda legs: all(legs[index].length < legs[index - 1].length
                                  for index in range(1, len(legs))),
                 "存在一条 leg 没有比前一条更短"),
        ]

    def soft(self):
        return super().soft() + [
            soft("shrink_ratio", (),
                 lambda legs: _mean_near([legs[index].length / legs[index - 1].length
                                          for index in range(1, len(legs))],
                                         (0.618, 0.786)),
                 "相邻 leg 的收缩比偏离 0.618/0.786", 1.0),
        ]
