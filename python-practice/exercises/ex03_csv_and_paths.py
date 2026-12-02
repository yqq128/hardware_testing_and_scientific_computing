"""第 3 课练习：Path 路径与 csv.DictReader 读表。

直接对应《四周学习计划》里的 8 行芯片小表（python-practice/data/chip_practice.csv）。

运行本文件看输出：
    uv run python python-practice/exercises/ex03_csv_and_paths.py

运行本课自动自检：
    uv run python python-practice/check.py 3
"""

import csv
from pathlib import Path
from typing import Any


def analyze_chip_csv(csv_path: Path) -> dict[str, Any]:
    """读取芯片首测/复测小表，统计无效行、分站点首测良率与复测后最终良率。

    输入 CSV 表头：part_id,site,pass_no,result
    口径约定：
    1. result 不是 "P" 也不是 "F"（如 "?"）记为无效行（invalid_rows += 1），不进入分母；
    2. 有效首测：pass_no == "1" 且 result in {"P", "F"}；
    3. 复测后最终良率：以“有有效首测的 part_id”为固定集合，每颗取最后一次有效结果。

    返回字典结构：
    {
        "invalid_rows": int,
        "total_first_pass": int,
        "first_pass_ok": int,
        "fpy": float | None,
        "final_ok": int,
        "final_yield": float | None,
        "by_site": {
            "1": {"passed": int, "total": int, "fpy": float | None},
            ...
        },
    }
    """
    # 提示：先用 with csv_path.open("r", encoding="utf-8", newline="") as f:
    # 再遍历 csv.DictReader(f)，记得 dict 里的字段都是字符串！
    _ = csv  # 占位，防止未使用导入警告；实现时可删掉这一行
    # TODO: 删掉下面的 raise，实现 CSV 解析与两个良率口径计算
    raise NotImplementedError("请完成 analyze_chip_csv")


if __name__ == "__main__":
    default_csv = Path(__file__).resolve().parents[1] / "data" / "chip_practice.csv"
    print(analyze_chip_csv(default_csv))
