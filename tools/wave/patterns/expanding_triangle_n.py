"""expanding_triangle_n：任意奇数 ≥3 浪的扩张三角形。"""

from pattern import _mean_near, hard, soft
from .fractal import FractalPattern


class ExpandingTriangleN(FractalPattern):
    """n 浪扩张三角形：后面每一条 leg 都比前一条长（逐浪放大）。

    expanding_triangle_5 继承它，只把浪数固定成 5，规则完全一致。
    """

    name = "expanding_triangle_n"
    label = "扩张三角形N"
    category = "corrective"
    extends = "fractal"
    is_elliot = False
    leg_count = None
    min_legs = 3
    description = "任意奇数 ≥3 浪的扩张三角形：每一条 leg 都比前一条更长。"

    def hard(self):
        return super().hard() + [
            hard("growing", (),
                 lambda legs: all(legs[index].length > legs[index - 1].length
                                  for index in range(1, len(legs))),
                 "存在一条 leg 没有比前一条更长"),
        ]

    def soft(self):
        return super().soft() + [
            soft("grow_ratio", (),
                 lambda legs: _mean_near([legs[index].length / legs[index - 1].length
                                          for index in range(1, len(legs))],
                                         (1.272, 1.618)),
                 "相邻 leg 的放大比偏离 1.272/1.618", 1.0),
        ]
