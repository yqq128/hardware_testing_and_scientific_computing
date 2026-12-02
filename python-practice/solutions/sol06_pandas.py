"""第 6 课参考答案：Pandas 表格核心 5 招。"""

from pathlib import Path

import numpy as np
import pandas as pd


def summarize_aoi_mini(csv_path: Path) -> pd.DataFrame:
    """清洗微型 AOI 数据并按设备汇总首检误报情况。"""
    raw = pd.read_csv(csv_path)
    clean = raw.drop_duplicates("inspection_id").copy()
    clean["is_first_pass"] = clean.groupby("product_id").cumcount() == 0

    verified_first = clean[
        clean["is_first_pass"] & clean["reference_result"].isin(["OK", "NG"])
    ].copy()
    verified_first["is_alarm"] = verified_first["aoi_result"] == "NG"
    verified_first["is_fp"] = (verified_first["aoi_result"] == "NG") & (
        verified_first["reference_result"] == "OK"
    )

    out = (
        verified_first.groupby("machine_id", sort=True)
        .agg(
            inspections=("inspection_id", "size"),
            alarms=("is_alarm", "sum"),
            false_positives=("is_fp", "sum"),
        )
        .reset_index()
    )
    out["fp_share_of_alarms"] = out["false_positives"] / out["alarms"].replace(0, np.nan)
    return out
