"""zigzag_n：通用锯齿，任意奇数 ≥3 浪。"""

from pattern import (_mean_near, _no_full_retrace, _progress_ratios, _retrace_ratios,
                     _same_direction_time_ratios, _trend_progress, hard, soft, time_tolerance)
from .fractal import FractalPattern


class ZigZagN(FractalPattern):
    """通用锯齿：任意奇数 ≥3 浪，整体沿同一方向推进（持续新高 / 新低）。

    把 ZigZag3 的形态规则按「浪数」推广，浪数不定时无法写死 leg 序号，
    因此 hard/soft 规则都用 waves=() 表示「输入是整条 leg 序列」：
    - hard：每个推动 leg（1,3,5…）越过前一推动 leg 的终点 —— 3 浪时即 c 越过 a；
            每个调整 leg（2,4,6…）回撤不破前一推动 leg 的起点 —— 3 浪时即 b 不破 a；
    - soft：推动 leg 之间的长度比、调整 leg 的回撤比、相邻同向 leg 的时长比。
    ZigZag3 继承它，只固定 leg_count=3，并把回撤目标准确到 0.5/0.618/0.786。
    """

    name = "zigzag_n"
    label = "锯齿N"
    category = "both"
    is_elliot = False
    leg_count = None                         # 任意奇数浪 ≥3
    extends = "fractal"
    progress_targets = (0.618, 1.0, 1.272)   # 推动 leg 长度比
    retrace_targets = (0.382, 0.5, 0.618)    # 调整 leg 回撤比
    time_targets = (1.0, 1.618)              # 相邻同向 leg 时长比
    description = "通用锯齿：任意奇数 ≥3 浪，推动 leg 依次延伸、调整 leg 不破前一推动 leg 起点。"

    def hard(self):
        return super().hard() + [
            hard("trend_progress", (), _trend_progress,
                 "推动 leg 没有依次越过前一推动 leg 的终点"),
            hard("no_full_retrace", (), _no_full_retrace,
                 "调整 leg 回撤跌破前一推动 leg 的起点"),
        ]

    def soft(self):
        return super().soft() + [
            soft("progress_ratio", (),
                 lambda legs: _mean_near(_progress_ratios(legs), self.progress_targets),
                 "推动 leg 之间的长度比偏离 0.618/1.0/1.272", 1.0),
            soft("retrace_ratio", (),
                 lambda legs: _mean_near(_retrace_ratios(legs), self.retrace_targets),
                 "调整 leg 的回撤比例偏离斐波那契区间", 1.0),
            soft("time_same_direction", (),
                 lambda legs: _mean_near(_same_direction_time_ratios(legs),
                                         self.time_targets, time_tolerance()),
                 "相邻同向 leg 的时长比偏离 1.0/1.618", 0.6),
        ]
