"""Python 基础练习一键自检脚本（面向新手，输出友好中文提示）。

用法：
    uv run python python-practice/check.py              # 检查全部 7 课练习
    uv run python python-practice/check.py 1            # 只检查第 1 课
    uv run python python-practice/check.py 1 3          # 检查第 1 和第 3 课
    uv run python python-practice/check.py --solutions  # 验证参考答案是否全部通过
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

PRACTICE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PRACTICE_ROOT / "data"


class CheckFailure(AssertionError):
    """带有清晰中文原因的断言异常，便于给出定位提示。"""


def _load_module(file_path: Path) -> ModuleType:
    """按文件路径动态导入练习或参考答案模块，不依赖 PYTHONPATH。"""
    spec = importlib.util.spec_from_file_location(file_path.stem, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载文件：{file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _expect_equal(label: str, actual, expected) -> None:
    if actual != expected:
        raise CheckFailure(f"[{label}] 期望 {expected!r}，实际返回 {actual!r}")


def _expect_close(
    label: str, actual: float | None, expected: float | None, tol: float = 1e-6
) -> None:
    if expected is None:
        if actual is not None:
            raise CheckFailure(f"[{label}] 期望 None，实际返回 {actual!r}")
        return
    if actual is None or not math.isclose(actual, expected, rel_tol=tol, abs_tol=tol):
        raise CheckFailure(f"[{label}] 期望约 {expected}，实际返回 {actual!r}")


# ---------------------------------------------------------------------------
# 各课检查逻辑
# ---------------------------------------------------------------------------


def _check_lesson_1(mod: ModuleType) -> None:
    _expect_equal("classify_aoi_score(0.5)", mod.classify_aoi_score(0.5), "NG")
    _expect_equal("classify_aoi_score(0.49)", mod.classify_aoi_score(0.49), "OK")
    _expect_equal("classify_aoi_score(0.7, 0.8)", mod.classify_aoi_score(0.7, 0.8), "OK")

    _expect_equal("safe_rate(3, 0) 分母为0保护", mod.safe_rate(3, 0), None)
    _expect_close("safe_rate(3, 5)", mod.safe_rate(3, 5), 0.6)

    cnt, rate = mod.summarize_alarms([0.1, 0.5, 0.9, 0.4])
    _expect_equal("summarize_alarms 报警数", cnt, 2)
    _expect_close("summarize_alarms 报警率", rate, 0.5)

    empty_cnt, empty_rate = mod.summarize_alarms([])
    _expect_equal("summarize_alarms 空列表报警数", empty_cnt, 0)
    _expect_equal("summarize_alarms 空列表报警率", empty_rate, None)


def _check_lesson_2(mod: ModuleType) -> None:
    counts = mod.count_by_machine([("M01", False), ("M03", True), ("M01", False), ("M03", True)])
    _expect_equal("count_by_machine", counts, {"M01": 0, "M03": 2})

    rates = mod.fpy_by_site([("1", True), ("1", False), ("2", True), ("2", True), ("2", False)])
    if set(rates) != {"1", "2"}:
        raise CheckFailure(f"[fpy_by_site] 返回键应为 {{'1', '2'}}，实际为 {set(rates)}")
    _expect_close("fpy_by_site site 1", rates["1"], 0.5)
    _expect_close("fpy_by_site site 2", rates["2"], 2 / 3)


def _check_lesson_3(mod: ModuleType) -> None:
    res = mod.analyze_chip_csv(DATA_DIR / "chip_practice.csv")
    _expect_equal("invalid_rows（? 行数）", res["invalid_rows"], 1)
    _expect_equal("total_first_pass（有效首测总颗数）", res["total_first_pass"], 5)
    _expect_equal("first_pass_ok", res["first_pass_ok"], 3)
    _expect_close("fpy（总体首测良率）", res["fpy"], 0.6)
    _expect_equal("final_ok", res["final_ok"], 4)
    _expect_close("final_yield（复测后最终良率）", res["final_yield"], 0.8)

    by_site = res["by_site"]
    _expect_equal("site 1 计数", (by_site["1"]["passed"], by_site["1"]["total"]), (1, 2))
    _expect_close("site 1 FPY", by_site["1"]["fpy"], 0.5)
    _expect_equal("site 2 计数", (by_site["2"]["passed"], by_site["2"]["total"]), (2, 3))
    _expect_close("site 2 FPY", by_site["2"]["fpy"], 2 / 3)


def _check_lesson_4(mod: ModuleType) -> None:
    _expect_close("parse_measurement(' 12.5 ')", mod.parse_measurement(" 12.5 "), 12.5)
    _expect_equal("parse_measurement 空串", mod.parse_measurement("   "), None)
    _expect_equal("parse_measurement 'nan'", mod.parse_measurement("NaN"), None)
    _expect_equal("parse_measurement 'inf'", mod.parse_measurement("inf"), None)
    _expect_equal("parse_measurement 'ERR'", mod.parse_measurement("ERR"), None)
    _expect_equal("parse_measurement 哨兵值 '1E+38'", mod.parse_measurement("1E+38"), None)

    summary = mod.summarize_measurements(["10.0", "20.0", "nan", "1E+38", "bad"])
    _expect_equal("summarize_measurements valid_count", summary["valid_count"], 2)
    _expect_equal("summarize_measurements invalid_count", summary["invalid_count"], 3)
    _expect_close("summarize_measurements mean", summary["mean"], 15.0)

    all_bad = mod.summarize_measurements(["?", "nan"])
    _expect_equal("全部脏数据时 mean 为 None", all_bad["mean"], None)


def _check_lesson_5(mod: ModuleType) -> None:
    tx = np.array([0, 0, 1, 0, 1, 1, 0, 1], dtype=np.uint8)
    rx = np.array([0, 0, 1, 1, 1, 1, 0, 1], dtype=np.uint8)
    err, ber = mod.count_bit_errors(tx, rx)
    _expect_equal("count_bit_errors 错误数", err, 1)
    _expect_close("count_bit_errors BER", ber, 0.125)

    syms = np.array([0.7 + 0.7j, -0.7 + 0.7j, -0.7 - 0.7j, 0.7 - 0.7j])
    decided = mod.qpsk_hard_decision(syms)
    if not isinstance(decided, np.ndarray) or decided.dtype != np.uint8:
        raise CheckFailure("[qpsk_hard_decision] 返回值必须是一维 np.uint8 数组")
    if not np.array_equal(decided, tx):
        raise CheckFailure(f"[qpsk_hard_decision] 期望 {tx.tolist()}，实际 {decided.tolist()}")

    _expect_close("zero_error_upper_95(400000)", mod.zero_error_upper_95(400_000), 7.4893026e-6)


def _check_lesson_6(mod: ModuleType) -> None:
    df = mod.summarize_aoi_mini(DATA_DIR / "aoi_mini.csv")
    if not isinstance(df, pd.DataFrame):
        raise CheckFailure("[summarize_aoi_mini] 返回值必须是 pandas.DataFrame")

    expected_cols = ["machine_id", "inspections", "alarms", "false_positives", "fp_share_of_alarms"]
    if list(df.columns) != expected_cols:
        raise CheckFailure(f"[列名] 期望 {expected_cols}，实际 {list(df.columns)}")

    got = df.set_index("machine_id")
    expected_machines = ["M01", "M02", "M03", "M04"]
    if list(got.index) != expected_machines:
        raise CheckFailure(f"[machine_id] 期望 {expected_machines}，实际 {list(got.index)}")

    _expect_equal(
        "M01 计数 (注意去重和排除复测)",
        tuple(got.loc["M01", ["inspections", "alarms", "false_positives"]].astype(int)),
        (2, 1, 1),
    )
    _expect_close("M01 fp_share_of_alarms", float(got.loc["M01", "fp_share_of_alarms"]), 1.0)
    _expect_equal(
        "M02 计数",
        tuple(got.loc["M02", ["inspections", "alarms", "false_positives"]].astype(int)),
        (1, 1, 0),
    )
    _expect_close("M02 fp_share_of_alarms", float(got.loc["M02", "fp_share_of_alarms"]), 0.0)
    _expect_equal(
        "M03 计数 (排除缺失 reference_result)",
        tuple(got.loc["M03", ["inspections", "alarms", "false_positives"]].astype(int)),
        (4, 2, 2),
    )
    _expect_close("M03 fp_share_of_alarms", float(got.loc["M03", "fp_share_of_alarms"]), 1.0)
    _expect_equal(
        "M04 计数",
        tuple(got.loc["M04", ["inspections", "alarms", "false_positives"]].astype(int)),
        (1, 0, 0),
    )
    if not pd.isna(got.loc["M04", "fp_share_of_alarms"]):
        raise CheckFailure("[M04 fp_share_of_alarms] 报警为 0 时必须保持 NaN，不能填 0")


def _check_lesson_7(mod: ModuleType) -> None:
    m03 = mod.MachineCounter("M03")
    _expect_equal("新对象初始 alarms 为 0", m03.alarms, 0)
    _expect_equal("0 报警时 fp_share_of_alarms 为 None", m03.fp_share_of_alarms(), None)

    m03.record("NG", None)  # 无参考判定应被忽略
    m03.record("NG", "OK")
    m03.record("NG", "OK")
    m03.record("NG", "NG")
    m03.record("OK", "OK")
    _expect_equal("M03 有效检测数", m03.inspections, 4)
    _expect_equal("M03 报警数", m03.alarms, 3)
    _expect_equal("M03 误报数", m03.false_positives, 2)
    _expect_close("M03 fp_share_of_alarms", m03.fp_share_of_alarms(), 2 / 3)

    m01 = mod.MachineCounter("M01")
    m01.record("OK", "OK")
    _expect_equal("独立实例 m01.inspections", m01.inspections, 1)
    _expect_equal("独立实例不影响 m03.inspections", m03.inspections, 4)

    rule_m03 = mod.AoiThresholdRule("M03", max_fp_share=0.5)
    rule_m01 = mod.AoiThresholdRule("M01", max_fp_share=0.5)
    _expect_equal("M03 命中阈值规则", rule_m03.is_triggered(m03), True)
    _expect_equal("机台不匹配不应触发", rule_m01.is_triggered(m03), False)
    _expect_equal("0 报警机台不应触发", rule_m01.is_triggered(m01), False)


@dataclass(frozen=True)
class LessonSpec:
    number: int
    title: str
    exercise_file: str
    solution_file: str
    checker: Callable[[ModuleType], None]


LESSONS: list[LessonSpec] = [
    LessonSpec(1, "基础语法与安全除法", "ex01_basics.py", "sol01_basics.py", _check_lesson_1),
    LessonSpec(2, "字典 dict 分组计数", "ex02_dicts.py", "sol02_dicts.py", _check_lesson_2),
    LessonSpec(
        3,
        "Path 与 csv.DictReader",
        "ex03_csv_and_paths.py",
        "sol03_csv_and_paths.py",
        _check_lesson_3,
    ),
    LessonSpec(
        4,
        "函数封装与脏数据容错",
        "ex04_functions_and_errors.py",
        "sol04_functions_and_errors.py",
        _check_lesson_4,
    ),
    LessonSpec(5, "NumPy 向量化", "ex05_numpy.py", "sol05_numpy.py", _check_lesson_5),
    LessonSpec(6, "Pandas 表格核心 5 招", "ex06_pandas.py", "sol06_pandas.py", _check_lesson_6),
    LessonSpec(
        7, "类（class）与 @dataclass", "ex07_classes.py", "sol07_classes.py", _check_lesson_7
    ),
]


def run_checks(
    lesson_numbers: list[int] | None = None, *, use_solutions: bool = False
) -> tuple[int, int]:
    """执行指定课次自检，返回 (通过数, 总检查数)。"""
    by_num = {spec.number: spec for spec in LESSONS}
    targets = [by_num[n] for n in lesson_numbers] if lesson_numbers else LESSONS

    passed = 0
    for spec in targets:
        target_path = (
            PRACTICE_ROOT / "solutions" / spec.solution_file
            if use_solutions
            else PRACTICE_ROOT / "exercises" / spec.exercise_file
        )
        prefix = f"第 {spec.number} 课（{spec.title}）"
        try:
            mod = _load_module(target_path)
            spec.checker(mod)
        except NotImplementedError as exc:
            print(f"⏳ {prefix}: 尚未完成 -> {exc}")
        except CheckFailure as exc:
            print(f"❌ {prefix}: {exc}")
        except Exception as exc:  # noqa: BLE001 - 给新手展示友好错误名和原因
            print(f"💥 {prefix}: 运行出错 ({type(exc).__name__}: {exc})")
        else:
            print(f"✅ {prefix}: 全部检查通过")
            passed += 1
    return passed, len(targets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Python 基础实战练习自检器")
    parser.add_argument(
        "lessons",
        nargs="*",
        type=int,
        choices=[spec.number for spec in LESSONS],
        help="要检查的课次编号（1-7），不填则检查全部",
    )
    parser.add_argument(
        "--solutions", action="store_true", help="检查参考答案（校验题目与测试本身）"
    )
    args = parser.parse_args(argv)

    passed, total = run_checks(args.lessons or None, use_solutions=args.solutions)
    print(f"\n结果汇总：{passed}/{total} 课通过")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
