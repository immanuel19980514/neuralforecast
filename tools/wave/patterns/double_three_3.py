"""double_three_3：双重三（w-x-y）。"""

from pattern import _connector_between, _near, _sideways, _subdivides_corrective, hard, soft
from .fractal import FractalPattern


class DoubleThree3(FractalPattern):
    """双重三（w-x-y）：两段调整结构由一条更小的 x 浪连接，整体横向。

    与 flat_3 / expanded_flat_3 的区别在「内部结构」：
    那两者只看三条 leg 的比例，这里要求 w、y 自身已展开成调整波型（x 是连接浪）。
    """

    name = "double_three_3"
    label = "双重三"
    category = "corrective"
    extends = "fractal"
    is_elliot = True
    leg_count = 3
    description = "双重三：w、y 是两段调整结构，中间的 x 是更小的连接浪，整体横向。"

    def hard(self):
        return super().hard() + [
            hard("x_is_connector", (),
                 lambda legs: _connector_between(legs, 1),
                 "x 浪没有同时小于左右两条 leg"),
            hard("sides_corrective", (),
                 lambda legs: (_subdivides_corrective(legs[0])
                               and _subdivides_corrective(legs[2])),
                 "w 或 y 已展开出内部结构，但不是调整波型"),
            hard("sideways", (), _sideways, "整体净位移过大，不是横向的复合调整"),
        ]

    def soft(self):
        return super().soft() + [
            soft("x_vs_w", (1, 2),
                 lambda w, x: _near(x.length / w.length, (0.382, 0.5, 0.618)),
                 "x 与 w 长度比偏离 0.382/0.618", 1.0),
            soft("y_vs_w", (1, 3),
                 lambda w, y: _near(y.length / w.length, (0.618, 1.0, 1.272)),
                 "y 与 w 长度比偏离 0.618~1.272", 0.9),
        ]
