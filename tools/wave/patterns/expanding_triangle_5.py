"""expanding_triangle_5：五浪扩张三角形（喇叭形）。"""

from pattern import _near, soft
from .expanding_triangle_n import ExpandingTriangleN


class ExpandingTriangle5(ExpandingTriangleN):
    """扩张三角形（喇叭形）：五浪 abcde，每一条 leg 都比前一条长。"""

    name = "expanding_triangle_5"
    label = "扩张三角形5"
    category = "corrective"
    extends = "expanding_triangle_n"
    is_elliot = True
    leg_count = 5
    description = "扩张三角形：五浪 abcde，1<2<3<4<5 逐浪放大。"

    def soft(self):
        return super().soft() + [
            soft("w3_vs_w1", (1, 3),
                 lambda w1, w3: _near(w3.length / w1.length, (1.272, 1.618)),
                 "3 与 1 长度比偏离 1.272/1.618", 1.0),
            soft("w5_vs_w3", (3, 5),
                 lambda w3, w5: _near(w5.length / w3.length, (1.272, 1.618)),
                 "5 与 3 长度比偏离 1.272/1.618", 1.0),
        ]
