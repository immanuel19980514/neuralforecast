"""contracting_triangle_5：五浪收敛三角形。"""

from pattern import _near, soft
from .contracting_triangle_n import ContractingTriangleN


class ContractingTriangle5(ContractingTriangleN):
    """收敛三角形：五浪 abcde，每一条 leg 都比前一条短。"""

    name = "contracting_triangle_5"
    label = "收敛三角形5"
    category = "corrective"
    extends = "contracting_triangle_n"
    is_elliot = True
    leg_count = 5
    description = "收敛三角形：五浪 abcde，1>2>3>4>5 逐浪收缩。"

    def soft(self):
        return super().soft() + [
            soft("w3_vs_w1", (1, 3), lambda w1, w3: _near(w3.length / w1.length, (0.618, 0.786)),
                 "3 与 1 长度比偏离 0.618/0.786", 1.0),
            soft("w5_vs_w3", (3, 5), lambda w3, w5: _near(w5.length / w3.length, (0.618, 0.786)),
                 "5 与 3 长度比偏离 0.618/0.786", 1.0),
        ]
