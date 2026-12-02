"""第 5 课参考答案：NumPy 向量化。"""

import numpy as np


def count_bit_errors(tx_bits: np.ndarray, rx_bits: np.ndarray) -> tuple[int, float]:
    """使用 NumPy 向量化统计错误比特数与 BER。"""
    errors = int(np.count_nonzero(tx_bits != rx_bits))
    ber = float(errors / len(tx_bits)) if len(tx_bits) else 0.0
    return errors, ber


def qpsk_hard_decision(symbols: np.ndarray) -> np.ndarray:
    """按实部/虚部正负完成 Gray QPSK 硬判决并展平为一维 uint8 数组。"""
    return np.column_stack((symbols.real < 0, symbols.imag < 0)).astype(np.uint8).ravel()


def zero_error_upper_95(total_bits: int) -> float:
    """零误码时的单侧 95% 置信上限。"""
    return float(-np.expm1(np.log(0.05) / total_bits))
