"""第 7 课练习：类（class）与 @dataclass（直通 aoi/diagnosis.py 与 mqe_agent/）。

运行本文件看输出：
    uv run python python-practice/exercises/ex07_classes.py

运行本课自动自检：
    uv run python python-practice/check.py 7
"""

from dataclasses import dataclass


class MachineCounter:
    """按单台设备累计有效首检数、报警数与误报数。

    提示：
    - __init__ 在新建对象 MachineCounter("M03") 时自动运行，用来给 self.xxx 赋初始值
    - self 代表“当前这台机台对象自己”
    """

    def __init__(self, machine_id: str) -> None:
        # TODO: 保存 self.machine_id，并把 inspections / alarms / false_positives 初始化为 0
        raise NotImplementedError("请完成 MachineCounter.__init__")

    def record(self, aoi_result: str, reference_result: str | None) -> None:
        """记录一条检测样本。

        规则：
        1. 若 reference_result 不是 "OK" 也不是 "NG"（例如 None 或 ""），直接 return 忽略；
        2. 否则 inspections 加 1；
        3. 若 aoi_result == "NG"，alarms 加 1；若同时 reference_result == "OK"，false_positives 加 1。
        """
        # TODO: 删掉下面的 raise，按规则更新计数属性
        raise NotImplementedError("请完成 MachineCounter.record")

    def fp_share_of_alarms(self) -> float | None:
        """返回已复判报警中的误报占比；没有报警时返回 None（避免除以 0）。"""
        # TODO: 删掉下面的 raise，判断 self.alarms == 0 的情况
        raise NotImplementedError("请完成 MachineCounter.fp_share_of_alarms")


@dataclass(frozen=True)
class AoiThresholdRule:
    """用 @dataclass 定义只读告警规则（不用手写 __init__，frozen=True 防止误改参数）。"""

    machine_id: str
    max_fp_share: float = 0.5

    def is_triggered(self, counter: MachineCounter) -> bool:
        """当 counter 对应同一台设备，且误报占比大于 max_fp_share 时返回 True。"""
        # 提示：先比对 counter.machine_id == self.machine_id；再拿 fp_share_of_alarms() 判断是否 None
        # TODO: 删掉下面的 raise，完成规则触发判断
        raise NotImplementedError("请完成 AoiThresholdRule.is_triggered")


if __name__ == "__main__":
    m03 = MachineCounter("M03")
    m03.record("NG", "OK")
    m03.record("NG", "OK")
    m03.record("NG", "NG")
    rule = AoiThresholdRule("M03", max_fp_share=0.5)
    print("误报占比：", m03.fp_share_of_alarms(), "是否告警：", rule.is_triggered(m03))
