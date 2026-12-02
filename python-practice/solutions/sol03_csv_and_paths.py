"""第 3 课参考答案：Path 路径与 csv.DictReader 读表。"""

import csv
from pathlib import Path
from typing import Any


def analyze_chip_csv(csv_path: Path) -> dict[str, Any]:
    """读取芯片首测/复测小表，统计无效行、分站点首测良率与复测后最终良率。"""
    invalid_rows = 0
    site_stats: dict[str, dict[str, int]] = {}
    first_pass_results: dict[str, str] = {}
    latest_valid_results: dict[str, tuple[int, str]] = {}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            result = row["result"].strip()
            if result not in {"P", "F"}:
                invalid_rows += 1
                continue

            part_id = row["part_id"].strip()
            site = row["site"].strip()
            pass_no = int(row["pass_no"])

            # 仅以有有效首测的芯片作为固定分母队列
            if pass_no == 1 and part_id not in first_pass_results:
                first_pass_results[part_id] = result
                bucket = site_stats.setdefault(site, {"passed": 0, "total": 0})
                bucket["total"] += 1
                if result == "P":
                    bucket["passed"] += 1

            prev = latest_valid_results.get(part_id)
            if prev is None or pass_no >= prev[0]:
                latest_valid_results[part_id] = (pass_no, result)

    total_first = len(first_pass_results)
    first_ok = sum(1 for r in first_pass_results.values() if r == "P")
    final_ok = sum(1 for pid in first_pass_results if latest_valid_results[pid][1] == "P")

    by_site = {
        site: {
            "passed": stats["passed"],
            "total": stats["total"],
            "fpy": stats["passed"] / stats["total"] if stats["total"] else None,
        }
        for site, stats in sorted(site_stats.items())
    }

    return {
        "invalid_rows": invalid_rows,
        "total_first_pass": total_first,
        "first_pass_ok": first_ok,
        "fpy": first_ok / total_first if total_first else None,
        "final_ok": final_ok,
        "final_yield": final_ok / total_first if total_first else None,
        "by_site": by_site,
    }
