"""impulse_5：5 浪推动，ImpulseN 的 5 浪专用版本。"""

from pattern import _near, hard, soft, time_tolerance
from .impulse_n import ImpulseN


class Impulse5(ImpulseN):
    """5 浪推动：2 不破 1 起点、3 越过 1 终点且不是最短、5 浪越过 3 浪终点、4 不与 1 重叠。"""

    name = "impulse_5"
    label = "推动5"
    category = "impulse"
    is_elliot = True
    leg_count = 5
    extends = "impulse_n"
    description = "推动浪：5 浪结构，3 浪越过 1 浪终点且不是最短，5 浪越过 3 浪终点，4 浪不与 1 浪重叠。"

    def hard(self):
        return super().hard() + [
            # 经典规则：3 浪不是最短（不短于 1、5 浪中较短的那个）
            hard("w3_not_shortest", (1, 3, 5),
                 lambda w1, w3, w5: w3.length >= min(w1.length, w5.length),
                 "3 浪是 1/3/5 中最短的一浪"),
        ]

    def soft(self):
        # 5 浪用更细的比例规则，去掉 ImpulseN 的通用比例规则，避免同一维度重复计分
        generic = {"progress_ratio", "retrace_ratio", "time_same_direction"}
        return [rule for rule in super().soft() if rule.name not in generic] + [
            soft("w2_retrace", (1, 2),
                 lambda w1, w2: _near(w2.length / w1.length, (0.382, 0.5, 0.618)),
                 "2 浪回撤比例偏离 0.382/0.5/0.618", 1.0),
            soft("w3_extension", (1, 3),
                 lambda w1, w3: _near(w3.length / w1.length, (1.618, 2.0, 2.618)),
                 "3 浪延伸比例偏离 1.618/2.618", 1.2),
            soft("w5_vs_w1", (1, 5),
                 lambda w1, w5: _near(w5.length / w1.length, (0.618, 1.0, 1.618)),
                 "5 浪与 1 浪长度比偏离 0.618/1.0/1.618", 0.9),
            soft("w4_retrace", (3, 4),
                 lambda w3, w4: _near(w4.length / w3.length, (0.236, 0.382, 0.5)),
                 "4 浪回撤 3 浪的比例偏离 0.236/0.382/0.5", 0.7),
            soft("time_w3", (1, 3),
                 lambda w1, w3: _near(w3.duration / w1.duration, (1.0, 1.618),
                                      time_tolerance()),
                 "3 浪与 1 浪时长比偏离 1.0/1.618", 0.5),
        ]
