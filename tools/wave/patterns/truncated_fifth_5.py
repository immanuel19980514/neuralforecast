"""truncated_fifth_5：失败的第 5 浪（truncated fifth）。"""

from pattern import _near, _subdivides_corrective, hard, soft
from .impulse_5 import Impulse5


class TruncatedFifth5(Impulse5):
    """失败的第 5 浪（truncated fifth）：5 浪没能越过 3 浪终点，其余推动浪规则照旧。

    与 Impulse5 的差别只有三条：
    - 同名覆盖 trend_progress：只要求 3 浪越过 1 浪终点，不要求 5 浪越过 3 浪终点；
    - 新增 w5_below_w3：5 浪终点不高于 3 浪终点，这正是“失败”的定义；
    - 新增 w5_subdivides_corrective：第 5 浪若已展开出内部结构（layer≥2），
      必须是调整波型（zigzag / flat …），而不是推动的 5 小浪。
    其余（2 不破 1 起点、4 不破 3 起点、4 不与 1 重叠、3 浪不是最短）全部继承。
    """

    name = "truncated_fifth_5"
    label = "失败第五浪"
    extends = "impulse_5"
    category = "impulse"
    is_elliot = True
    leg_count = 5
    description = ("失败的第 5 浪：4 浪不与 1 浪重叠、3 浪不是最短且越过 1 浪终点，"
                   "但 5 浪未能越过 3 浪终点。")

    def hard(self):
        return super().hard() + [
            # 同名覆盖 Impulse5 继承来的 trend_progress：失败 5 浪不要求 5 浪越过 3 浪终点
            hard("trend_progress", (1, 3),
                 lambda w1, w3: w3.right_price > w1.right_price, "3 浪没有越过 1 浪终点"),
            hard("w5_below_w3", (3, 5),
                 lambda w3, w5: w5.right_price <= w3.right_price,
                 "5 浪越过了 3 浪终点，不是失败的第 5 浪"),
            # 经典要求：失败的第 5 浪自身是一段调整结构（如 zigzag），不是推动的 5 小浪
            hard("w5_subdivides_corrective", "last", _subdivides_corrective,
                 "第 5 浪已展开出内部结构，但不是调整波型"),
        ]

    def soft(self):
        return super().soft() + [
            soft("w5_truncation", (3, 5),
                 lambda w3, w5: _near(w5.length / w3.length, (0.618, 0.786, 1.0)),
                 "失败 5 浪与 3 浪的长度比偏离 0.618/0.786/1.0", 0.8),
        ]
