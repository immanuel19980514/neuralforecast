"""zigzag_3：abc 锯齿调整，ZigZagN 的 3 浪特例。"""

from .zigzag_n import ZigZagN


class ZigZag3(ZigZagN):
    """abc 锯齿调整：b 不回破 a 起点，c 超过 a 终点（ZigZagN 的 3 浪特例）。"""

    name = "zigzag_3"
    label = "锯齿3"
    leg_count = 3
    category = "corrective"
    is_elliot = True
    extends = "zigzag_n"
    retrace_targets = (0.5, 0.618, 0.786)
    description = "锯齿调整：3 浪 abc，b 回撤不破 a 起点，c 越过 a 终点。"
