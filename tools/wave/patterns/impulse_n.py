"""impulse_n：通用推动浪，任意奇数 ≥5 浪。"""

from pattern import _no_overlap, hard
from .zigzag_n import ZigZagN


class ImpulseN(ZigZagN):
    """通用推动浪：任意奇数 ≥5 浪，整体单向推进，且回调不回到前两浪的价格区间。

    在 ZigZagN 的「推动 leg 依次延伸 + 调整 leg 不破起点」之上，加两条推动浪特有的硬规则：
    - 至少 5 条 leg：3 浪只可能是锯齿，不是推动浪；
    - 回调 leg 不进入两条 leg 之前的推动 leg 区间（1 起编号：第 j 条 leg 的终点
      必须高于第 j-3 条 leg 的终点，j 取偶数）—— 5 浪时即「4 浪不与 1 浪重叠」。
    Impulse5 是它的 5 浪专用版本：规则更细，且不要求 5 浪越过 3 浪终点。
    """

    name = "impulse_n"
    label = "推动N"
    category = "impulse"
    leg_count = None
    is_elliot = False
    extends = "zigzag_n"
    description = "通用推动浪：任意奇数 ≥5 浪，推动 leg 依次延伸，回调不破起点且不重叠前浪。"

    def hard(self):
        return super().hard() + [
            hard("five_or_more", (), lambda legs: len(legs) >= 5, "推动浪至少要有 5 条 leg"),
            hard("no_overlap", (), _no_overlap, "回调 leg 与两条 leg 之前的推动 leg 价格重叠"),
        ]
