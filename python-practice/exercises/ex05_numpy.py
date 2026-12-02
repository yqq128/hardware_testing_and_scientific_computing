"""第 5 课练习：NumPy 向量化（直接衔接 qpsk/pipeline.py）。

运行本文件看输出：
    uv run python python-practice/exercises/ex05_numpy.py

运行本课自动自检：
    uv run python python-practice/check.py 5
"""

import numpy as np


def count_bit_errors(tx_bits: np.ndarray, rx_bits: np.ndarray) -> tuple[int, float]:
    """使用 NumPy 向量化统计错误比特数和 BER（禁止手写 for 循环）。

    提示：np.count_nonzero(tx_bits != rx_bits)
    返回：(error_count, ber)
    """
    # TODO: 删掉下面的 raise，补全向量化误码统计
    raise NotImplementedError("请完成 count_bit_errors")


def qpsk_hard_decision(symbols: np.ndarray) -> np.ndarray:
    """对接收到的复数 QPSK 符号做硬判决，还原为一维 uint8 比特数组。

    映射规则（与 qpsk/pipeline.py 一致）：
    - 实部 symbols.real < 0 判为比特 1，否则为 0
    - 虚部 symbols.imag < 0 判为比特 1，否则为 0
    - 每个符号按 [I位, Q位] 交错展平为一维 np.uint8 数组

    提示：np.column_stack((..., ...)).astype(np.uint8).ravel()
    """
    # TODO: 删掉下面的 raise，补全硬判决一行表达式
    raise NotImplementedError("请完成 qpsk_hard_decision")


def zero_error_upper_95(total_bits: int) -> float:
    """零误码时的单侧 95% 置信上限：1 - 0.05**(1/N) = -expm1(log(0.05) / N)。"""
    # TODO: 删掉下面的 raise，使用 np.expm1 和 np.log 返回 float
    raise NotImplementedError("请完成 zero_error_upper_95")


if __name__ == "__main__":
    tx = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.uint8)
    rx = np.array([0, 0, 1, 1, 1, 1, 0, 1], dtype=np.uint8)
    print("误码统计：", count_bit_errors(tx, rx))
    syms = np.array([0.7 + 0.7j, -0.7 + 0.7j, -0.7 - 0.7j, 0.7 - 0.7j])
    print("硬判决结果：", qpsk_hard_decision(syms))
    print("40 万比特零误码上限：", zero_error_upper_95(400_000))
