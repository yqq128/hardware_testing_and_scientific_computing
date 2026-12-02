"""第 2 课练习：字典 dict 分组计数。

运行本文件看输出：
    uv run python python-practice/exercises/ex02_dicts.py

运行本课自动自检：
    uv run python python-practice/check.py 2
"""


def count_by_machine(records: list[tuple[str, bool]]) -> dict[str, int]:
    """统计每台设备的报警次数。

    参数 records 的每个元素是 (machine_id, is_alarm)，例如 [("M01", False), ("M03", True)]。
    要求：出现过的每台设备都要在结果字典里（就算报警 0 次也要记为 0）。
    提示：counts[machine] = counts.get(machine, 0) + ...
    """
    # TODO: 删掉下面的 raise，用 dict 完成分组累加
    raise NotImplementedError("请完成 count_by_machine")


def fpy_by_site(records: list[tuple[str, bool]]) -> dict[str, float]:
    """按测试站点 site 计算首测良率（FPY = 通过数 / 该站点总数）。

    参数 records 的每个元素是 (site, passed)，例如 [("1", True), ("1", False), ("2", True)]。
    提示：可以先分别用两个字典统计每个 site 的总数 total[site] 和通过数 passed_cnt[site]，
    最后再遍历字典算比率。
    """
    # TODO: 删掉下面的 raise，按 site 统计总数与通过数并计算良率
    raise NotImplementedError("请完成 fpy_by_site")


if __name__ == "__main__":
    print("报警计数：", count_by_machine([("M01", False), ("M03", True), ("M03", True)]))
    print("站点良率：", fpy_by_site([("1", True), ("1", False), ("2", True), ("2", True)]))
