"""diagonal_n：通用楔形，任意奇数 ≥3 浪。"""

from pattern import (_deep_retrace, _diagonal_overlap, _mean_near, _shrinking_same_direction,
                       hard, soft)
from .fractal import FractalPattern


class DiagonalN(FractalPattern):
    """通用楔形（diagonal）：任意奇数 ≥3 浪。

    ending_diagonal_5 / leading_diagonal_5 把浪数写死成 5，3 浪、7 浪的楔形
    匹配不到任何波型；这里把楔形的三个几何特征按浪数推广：
    - 同向 leg 逐段收缩（3 浪时即 c 短于 a）；
    - 回调 leg 与前一条推动 leg 的区间重叠（5 浪以上看 4 浪是否回到 1 浪终点之内）；
    - 回调 leg 深度回撤（≥38.2%），这是楔形区别于锯齿的地方。
    """

    name = "diagonal_n"
    label = "楔形N"
    category = "impulse"
    extends = "fractal"
    is_elliot = False
    leg_count = None
    min_legs = 3
    description = "通用楔形：任意奇数 ≥3 浪，同向 leg 逐段收缩、回调 leg 深回撤且与前浪重叠。"

    def hard(self):
        return super().hard() + [
            hard("shrinking", (), _shrinking_same_direction,
                 "同向 leg 没有逐段收缩"),
            hard("overlap", (), _diagonal_overlap,
                 "回调 leg 没有进入前一条推动 leg 的区间"),
            hard("deep_retrace", (), _deep_retrace,
                 "回调 leg 回撤不足 38.2%"),
        ]

    def soft(self):
        return super().soft() + [
            soft("shrink_ratio", (),
                 lambda legs: _mean_near([legs[index].length / legs[index - 2].length
                                          for index in range(2, len(legs), 2)],
                                         (0.618, 0.786)),
                 "同向 leg 的收缩比偏离 0.618/0.786", 1.0),
        ]
