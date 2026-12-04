"""split(int num) 轴长不整除的 skip 判定回归测试。

运行：``python -m pytest tester/tests/test_split_divisibility_skip.py -q``
"""

from __future__ import annotations

from tester.accuracy import split_num_not_divisible


class _Cfg:
    """只提供判定需要的 shape，不需要真实 tensor。"""

    def __init__(self, shape):
        self.shape = list(shape)


def test_split_detects_indivisible_axis():
    hit, reason = split_num_not_divisible(
        "paddle.split", [_Cfg([1, 8192, 8192]), 2], {}
    )
    assert hit is True
    assert "not divisible by 2" in reason


def test_split_axis_negative_and_explicit():
    hit, _ = split_num_not_divisible(
        "paddle.split", [_Cfg([2, 4, 4]), 2], {"axis": -1}
    )
    assert hit is False  # 最后一维 4 可整除
    hit, _ = split_num_not_divisible(
        "paddle.split", [_Cfg([2, 3, 4]), 2], {"axis": 1}
    )
    assert hit is True  # 第 1 维 3 不整除
    hit, _ = split_num_not_divisible(
        "paddle.split", [_Cfg([2, 4, 3]), 2], {"axis": 2}
    )
    assert hit is True


def test_split_list_sections_and_other_api_not_skipped():
    hit, _ = split_num_not_divisible(
        "paddle.split", [_Cfg([1, 8192, 8192]), [8192, 8192]], {"axis": -1}
    )
    assert hit is False
    hit, _ = split_num_not_divisible("paddle.concat", [_Cfg([1, 2]), _Cfg([1, 2])], {})
    assert hit is False


def test_split_zero_dim_is_divisible():
    hit, _ = split_num_not_divisible("paddle.split", [_Cfg([0, 1024, 4096]), 2], {})
    assert hit is False
