"""第 6 课练习：Pandas 表格核心 5 招（直通 aoi/data.py 与 aoi/metrics.py）。

运行本文件看输出：
    uv run python python-practice/exercises/ex06_pandas.py

运行本课自动自检：
    uv run python python-practice/check.py 6
"""

from pathlib import Path

import numpy as np
import pandas as pd


def summarize_aoi_mini(csv_path: Path) -> pd.DataFrame:
    """清洗微型 AOI 数据并按设备汇总首检误报情况。

    必须严格按以下 4 步处理（与 aoi/data.py 口径一致）：
    1. 读取 csv_path，按 inspection_id 去重（保持原序，不要按 product_id 去重）；
    2. 按 product_id 分组标记首检：只有每件产品的第 1 条记录保留（cumcount() == 0）；
    3. 过滤出 reference_result 在 ["OK", "NG"] 中的记录；
    4. 按 machine_id 升序汇总以下 5 列：
       ["machine_id", "inspections", "alarms", "false_positives", "fp_share_of_alarms"]
       其中：
       - alarms：aoi_result == "NG" 的条数
       - false_positives：(aoi_result == "NG") 且 (reference_result == "OK") 的条数
       - fp_share_of_alarms：false_positives / alarms（alarms 为 0 时填 np.nan，不要填 0）
    """
    _ = np  # 占位，实现后可删除
    _ = pd  # 占位，实现后可删除
    # TODO: 删掉下面的 raise，用 Pandas 实现上述 4 步汇总并返回 DataFrame
    raise NotImplementedError("请完成 summarize_aoi_mini")


if __name__ == "__main__":
    mini_csv = Path(__file__).resolve().parents[1] / "data" / "aoi_mini.csv"
    print(summarize_aoi_mini(mini_csv))
