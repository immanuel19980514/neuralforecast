"""triple_three_5：三重三（w-x-y-x-z）。"""

from pattern import _connector_between, _near, _sideways, _subdivides_corrective, hard, soft
from .fractal import FractalPattern


class TripleThree5(FractalPattern):
    """三重三（w-x-y-x-z）：三段调整由两条更小的连接浪串起来，整体横向。"""

    name = "triple_three_5"
    label = "三重三"
    category = "corrective"
    extends = "fractal"
    is_elliot = True
    leg_count = 5
    description = "三重三：w、y、z 是三段调整结构，两条 x 是更小的连接浪，整体横向。"

    def hard(self):
        return super().hard() + [
            hard("x_is_connector", (),
                 lambda legs: (_connector_between(legs, 1) and _connector_between(legs, 3)),
                 "连接浪 x 没有同时小于左右两条 leg"),
            hard("sides_corrective", (),
                 lambda legs: all(_subdivides_corrective(legs[index]) for index in (0, 2, 4)),
                 "w/y/z 已展开出内部结构，但不是调整波型"),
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
