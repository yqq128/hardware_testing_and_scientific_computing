"""第 7 课参考答案：类（class）与 @dataclass。"""

from dataclasses import dataclass


class MachineCounter:
    """按单台设备累计有效首检数、报警数与误报数。"""

    def __init__(self, machine_id: str) -> None:
        self.machine_id = machine_id
        self.inspections = 0
        self.alarms = 0
        self.false_positives = 0

    def record(self, aoi_result: str, reference_result: str | None) -> None:
        """记录一条有效参考判定的检测样本。"""
        if reference_result not in {"OK", "NG"}:
            return
        self.inspections += 1
        if aoi_result == "NG":
            self.alarms += 1
            if reference_result == "OK":
                self.false_positives += 1

    def fp_share_of_alarms(self) -> float | None:
        """返回已复判报警中的误报占比；没有报警时返回 None。"""
        if self.alarms == 0:
            return None
        return self.false_positives / self.alarms


@dataclass(frozen=True)
class AoiThresholdRule:
    """只读告警阈值规则配置。"""

    machine_id: str
    max_fp_share: float = 0.5

    def is_triggered(self, counter: MachineCounter) -> bool:
        """判断传入机台统计对象是否命中该规则。"""
        if counter.machine_id != self.machine_id:
            return False
        share = counter.fp_share_of_alarms()
        return share is not None and share > self.max_fp_share
