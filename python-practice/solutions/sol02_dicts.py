"""第 2 课参考答案：字典 dict 分组计数。"""


def count_by_machine(records: list[tuple[str, bool]]) -> dict[str, int]:
    """统计每台设备的报警次数（出现过但报警 0 次的设备也保留为 0）。"""
    counts: dict[str, int] = {}
    for machine_id, is_alarm in records:
        counts[machine_id] = counts.get(machine_id, 0) + (1 if is_alarm else 0)
    return counts


def fpy_by_site(records: list[tuple[str, bool]]) -> dict[str, float]:
    """按测试站点 site 计算首测良率（FPY）。"""
    totals: dict[str, int] = {}
    passed_counts: dict[str, int] = {}
    for site, passed in records:
        totals[site] = totals.get(site, 0) + 1
        passed_counts[site] = passed_counts.get(site, 0) + (1 if passed else 0)

    return {site: passed_counts[site] / totals[site] for site in totals}
