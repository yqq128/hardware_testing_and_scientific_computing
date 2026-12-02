"""第 4 课参考答案：函数封装、异常处理与脏数据容错。"""

import math
from typing import Any


def parse_measurement(raw: str) -> float | None:
    """安全将测量值字符串转为浮点数，遇到空值、非数字或 ATE 哨兵值返回 None。"""
    text = raw.strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value >= 1e37:
        return None
    return value


def summarize_measurements(raw_values: list[str]) -> dict[str, Any]:
    """统计一组原始测量字符串的有效个数、脏数据个数与均值。"""
    valid: list[float] = []
    invalid_count = 0
    for item in raw_values:
        parsed = parse_measurement(item)
        if parsed is None:
            invalid_count += 1
        else:
            valid.append(parsed)
    return {
        "valid_count": len(valid),
        "invalid_count": invalid_count,
        "mean": sum(valid) / len(valid) if valid else None,
    }
