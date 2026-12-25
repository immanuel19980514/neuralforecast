"""leading_diagonal_5：引导楔形（与终结楔形同一几何，用 soft 区分回撤深度）。"""

from pattern import _near, soft
from .ending_diagonal_5 import EndingDiagonal5


class LeadingDiagonal5(EndingDiagonal5):
    """引导楔形：与终结楔形是**同一种几何形态**，不是上下镜像。

    楔形（diagonal）的端点是“4 浪与 1 浪重叠 + 3、5 浪逐段收缩”，
    引导与终结的区别不在形状，而在它在父浪中的**位置**和**内部结构**：
    - 引导楔形：出现在父浪的第 1 浪或 A 浪，内部是 5-3-5-3-5（各子浪为推动结构）；
    - 终结楔形：出现在父浪的第 5 浪或 C 浪，内部是 3-3-3-3-3（各子浪为调整结构）。
    端点只有 6 个枢轴时两者无法区分，所以这里沿用同一套 hard 规则，
    只用 soft 规则区分：引导楔形的 2、4 浪回撤更深（0.618~0.786）。
    位置与内部结构的硬性判定要等 MultiWave/父子波浪识别落地后再加。

    注意：它与 ending_diagonal 的 hard 规则完全一致，同时启用时同一个窗口会出两条候选，
    建议按需只开其中一个（config.patterns）。
    """

    name = "leading_diagonal_5"
    label = "引导楔形"
    extends = "ending_diagonal_5"
    category = "impulse"
    is_elliot = True
    leg_count = 5
    description = "引导楔形：4 浪与 1 浪重叠、3 与 5 逐段收缩，2/4 浪回撤较深（0.618~0.786）。"

    def soft(self):
        return super().soft() + [
            soft("w2_retrace", (1, 2),
                 lambda w1, w2: _near(w2.length / w1.length, (0.618, 0.786)),
                 "2 浪回撤比例偏离 0.618/0.786（引导楔形回撤较深）", 0.8),
            soft("w4_retrace", (3, 4),
                 lambda w3, w4: _near(w4.length / w3.length, (0.618, 0.786)),
                 "4 浪回撤比例偏离 0.618/0.786（引导楔形回撤较深）", 0.8),
        ]
