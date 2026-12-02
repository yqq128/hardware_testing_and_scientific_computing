import importlib.util
import sys
from pathlib import Path

from aoi.paths import PROJECT_ROOT


def _load_checker():
    checker_path = PROJECT_ROOT / "python-practice" / "check.py"
    spec = importlib.util.spec_from_file_location("python_practice_check", checker_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_python_practice_solutions_all_pass():
    checker = _load_checker()
    passed, total = checker.run_checks(use_solutions=True)
    assert total == 7
    assert passed == 7


def test_python_practice_exercises_report_todo_gracefully(capsys):
    checker = _load_checker()
    # 未修改前，练习模板应平稳提示“尚未完成”，不能抛未捕获异常导致 CLI 崩溃
    exit_code = checker.main([])
    out = capsys.readouterr().out
    assert exit_code in (0, 1)
    assert "结果汇总：" in out


def test_python_practice_data_files_exist():
    data_dir = Path(PROJECT_ROOT) / "python-practice" / "data"
    assert (data_dir / "chip_practice.csv").exists()
    assert (data_dir / "aoi_mini.csv").exists()
