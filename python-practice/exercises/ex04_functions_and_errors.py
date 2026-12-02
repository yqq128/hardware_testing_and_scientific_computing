"""第 4 课练习：函数封装、异常处理与脏数据容错。

运行本文件看输出：
    uv run python python-practice/exercises/ex04_functions_and_errors.py

运行本课自动自检：
    uv run python python-practice/check.py 4
"""

import math
from typing import Any


def parse_measurement(raw: str) -> float | None:
    """把测试日志里的测量值字符串安全转成浮点数。

    遇到以下脏数据时必须返回 None（不能抛异常）：
    - 空白字符串 "" / "   "
    - "nan" / "NaN" / "inf"
    - 无法转成数字的文本（如 "ERR"、"?"）
    - ATE 哨兵值（>= 1e37，例如 "1E+38"）
    """
    # 提示：用 try ... except ValueError 捕获非法数字字符串；用 math.isnan / math.isinf 判断非有限数
    _ = math  # 占位，防止未使用导入警告；实现时可删掉这一行
    # TODO: 删掉下面的 raise，补全安全解析逻辑
    raise NotImplementedError("请完成 parse_measurement")


def summarize_measurements(raw_values: list[str]) -> dict[str, Any]:
    """批量解析一组原始读数，返回有效数、脏数据数和平均值。

    返回结构：{"valid_count": int, "invalid_count": int, "mean": float | None}
    若没有任何有效读数，mean 返回 None。
    """
    # TODO: 删掉下面的 raise，复用 parse_measurement 完成统计
    raise NotImplementedError("请完成 summarize_measurements")


if __name__ == "__main__":
    samples = ["12.5", " 13.5 ", "nan", "1E+38", "ERR", ""]
    print(summarize_measurements(samples))
