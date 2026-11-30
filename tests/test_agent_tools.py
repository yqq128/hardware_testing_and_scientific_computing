"""8 个智能体工具：数值与原模块一致、溯源完整、产物隔离、缺文件有友好报错。

工具只是在现有模块外包一层，所以测试的重点不是重复验证统计公式（原模块已有各自的测试），
而是证明：包装没有改变数字、每次调用都带齐溯源、图只落在智能体自己的目录。
"""

import json
import os
from pathlib import Path

import pandas as pd
import pytest
import yaml

from aoi import data as aoi_data
from aoi import diagnosis
from aoi.metrics import overall_summary
from chiptest import data as chip_data
from mqe_agent import tools as tools_module
from mqe_agent.provenance import ConfigError, ToolEnvelope, load_mailbox, load_yaml
from mqe_agent.tools import AoiTools, ChipTestTools, History, QpskTools
from qpsk import pipeline as qpsk

PROTECTED = ("dashboard", "chip", "qpsk")  # 前三个模块各自的产物目录，智能体绝不能碰


@pytest.fixture
def kit(agent_root, tmp_path, monkeypatch):
    """三个 Toolkit 共享一份 history，图片写到 tmp_path（和真实用法一致）。"""
    monkeypatch.setenv("AOI_ROOT", str(agent_root))
    history = History()
    return (
        AoiTools(history, tmp_path),
        ChipTestTools(history, tmp_path),
        QpskTools(history, tmp_path),
        history,
    )


def call(fn, **kwargs) -> dict:
    """调用工具并解析它返回给模型的 JSON：测试看到的就是模型看到的。"""
    return json.loads(fn(**kwargs))


def snapshot(directory: Path) -> dict[str, int]:
    return {str(p): p.stat().st_mtime_ns for p in sorted(directory.rglob("*")) if p.is_file()}


# ---------------------------------------------------------------------------
# 注册与协议
# ---------------------------------------------------------------------------


def test_three_toolkits_expose_exactly_the_eight_intent_level_tools(kit):
    aoi, chip, qpsk_tools, _ = kit
    names = {name for toolkit in (aoi, chip, qpsk_tools) for name in toolkit.functions}
    assert names == {
        "query_aoi_overview",
        "diagnose_aoi_anomalies",
        "inspect_aoi_review_model",
        "query_chip_yield",
        "diagnose_chip_hotspots",
        "analyze_chip_wafer_pat_efficiency",
        "query_qpsk_ber_baseline",
        "run_qpsk_simulation",
    }


def test_tool_parameters_are_described_for_the_model(kit):
    """Agno 把 docstring 的 Args 段当作参数说明发给模型；缺了模型就只能猜参数含义。"""
    for toolkit in kit[:3]:
        for name, function in toolkit.functions.items():
            function.process_entrypoint()
            props = function.parameters["properties"]
            assert function.description, name
            assert all(p.get("description") for p in props.values()), name


# ---------------------------------------------------------------------------
# AOI：数字与原模块一致
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def first(python_run):
    return aoi_data.first_pass(aoi_data.load_clean(python_run[0].clean))


@pytest.fixture(scope="module")
def verified(first):
    return aoi_data.with_reference(first)


def test_aoi_overview_matches_overall_summary(kit, first, verified):
    out = call(kit[0].query_aoi_overview, include_plot=False)
    expected = overall_summary(verified)
    metrics = out["data"]["simulated_truth_metrics"]
    assert out["status"] == "ok"
    assert metrics["fpr"] == pytest.approx(expected["fpr"])
    assert metrics["alarms"] == expected["alarms"]
    assert out["data"]["inspections"] == len(first)
    assert out["data"]["by_machine"][0].keys() >= {"machine_id", "fpr"}


def test_aoi_overview_filters_by_machine_and_day(kit, verified):
    out = call(
        kit[0].query_aoi_overview,
        start_date="2026-10-14",
        end_date="2026-10-14",
        machine_ids=["M03"],
        include_plot=False,
    )
    cell = verified[(verified["machine_id"] == "M03") & (verified["date"] == "2026-10-14")]
    assert out["data"]["simulated_truth_metrics"]["fp"] == int(cell["is_false_positive"].sum())
    assert out["provenance"]["scope"]["machines"] == ["M03"]
    assert out["provenance"]["scope"]["start_date"] == "2026-10-14"


def test_aoi_diagnosis_finds_m03_oct14_and_the_cross_machine_batch(kit, verified):
    out = call(kit[0].diagnose_aoi_anomalies, include_plot=False)
    peak = out["data"]["peak_cell"]
    expected = diagnosis.drill_down(verified, "M03", pd.Timestamp("2026-10-14"))
    assert (peak["machine"], peak["day"]) == ("M03", "2026-10-14")
    assert peak["fisher_p"] == pytest.approx(expected.fisher_p)
    assert peak["target_fp"] == expected.target_fp
    assert out["data"]["cross_machine_batch"] == "B081"


def test_aoi_diagnosis_explicit_cell_overrides_the_peak(kit, verified):
    out = call(
        kit[0].diagnose_aoi_anomalies, machine_id="m04", day="2026-10-14", include_plot=False
    )
    assert out["status"] == "ok"
    assert out["data"]["peak_cell"]["machine"] == "M04"  # 大小写不敏感


def test_review_model_default_target_reads_the_pipeline_metrics_file(kit, python_run):
    out = call(kit[0].inspect_aoi_review_model, include_plot=False)
    saved = json.loads(python_run[0].metrics.read_text())
    assert out["provenance"]["scope"]["metrics_source"] == "model_metrics.json"
    assert out["data"]["test"]["workload_reduction"] == pytest.approx(
        saved["test"]["workload_reduction"]
    )


def test_review_model_lower_recall_target_releases_more_and_says_so(kit):
    base = call(kit[0].inspect_aoi_review_model, include_plot=False)["data"]
    relaxed = call(kit[0].inspect_aoi_review_model, target_recall=0.9, include_plot=False)["data"]
    assert relaxed["target_recall_on_valid"] == 0.9  # 口径写的是本次的目标，不是模块常量
    assert relaxed["chosen_threshold"] > base["chosen_threshold"]
    assert relaxed["test"]["workload_reduction"] > base["test"]["workload_reduction"]
    lo, hi = relaxed["test"]["recall_ci95"]
    assert lo <= relaxed["test"]["recall"] <= hi


@pytest.mark.parametrize("bad", [0, -0.1, 1.5])
def test_review_model_rejects_invalid_target_recall(kit, bad):
    out = call(kit[0].inspect_aoi_review_model, target_recall=bad)
    assert out["status"] == "error"
    assert "target_recall" in out["summary"]


# ---------------------------------------------------------------------------
# 溯源
# ---------------------------------------------------------------------------


def test_first_pass_only_false_attaches_the_double_counting_warning(kit):
    first = call(kit[0].query_aoi_overview, include_plot=False)
    every = call(kit[0].query_aoi_overview, first_pass_only=False, include_plot=False)
    assert not any("重复计数" in c for c in first["provenance"]["caveats"])
    assert any("重复计数" in c for c in every["provenance"]["caveats"])
    assert every["data"]["inspections"] > first["data"]["inspections"]


def test_every_tool_returns_a_complete_provenance_block(kit, agent_root):
    aoi, chip, qpsk_tools, _ = kit
    calls = [
        (aoi.query_aoi_overview, {}),
        (aoi.diagnose_aoi_anomalies, {}),
        (aoi.inspect_aoi_review_model, {}),
        (chip.query_chip_yield, {}),
        (chip.diagnose_chip_hotspots, {}),
        (chip.analyze_chip_wafer_pat_efficiency, {}),
        (qpsk_tools.query_qpsk_ber_baseline, {}),
        (qpsk_tools.run_qpsk_simulation, {"bits_per_point": 4_000}),
    ]
    for fn, kwargs in calls:
        out = call(fn, include_plot=False, **kwargs)
        assert out["status"] == "ok", (fn.__name__, out["summary"])
        prov = out["provenance"]
        assert prov["domain"] in {"aoi", "chiptest", "qpsk"}, fn.__name__
        assert prov["sources"], fn.__name__
        for source in prov["sources"]:
            assert source["rows_total"] > 0 and source["modified"], (fn.__name__, source)
            if Path(source["path"]).is_absolute():  # 只有写到工程外的仿真 CSV 才允许绝对路径
                assert not Path(source["path"]).is_relative_to(agent_root), source
            else:
                assert (agent_root / source["path"]).is_file(), source
        assert prov["scope"], fn.__name__
        assert prov["metric_definitions"], fn.__name__
        assert prov["caveats"], fn.__name__
        assert out["summary"], fn.__name__


def test_chiptest_provenance_scope_records_lot_and_station(kit):
    out = call(kit[1].query_chip_yield, lot_ids=["l04"], stations=["t02"], include_plot=False)
    scope = out["provenance"]["scope"]
    assert scope["lot_ids"] == ["L04"] and scope["stations"] == ["T02"]
    assert out["data"]["overall"]["dies"] == out["provenance"]["sources"][0]["rows_used"]


def test_qpsk_provenance_records_experiment_parameters_instead_of_a_time_range(kit):
    out = call(kit[2].run_qpsk_simulation, bits_per_point=4_000, seed=7, include_plot=False)
    scope = out["provenance"]["scope"]
    assert (scope["bits_per_point"], scope["seed"], scope["noise_scale"]) == (4_000, 7, 1.0)
    assert "start_date" not in scope


# ---------------------------------------------------------------------------
# ChipTest
# ---------------------------------------------------------------------------


def test_chip_yield_filters_and_matches_a_manual_count(kit, chip_run):
    paths, _ = chip_run
    out = call(kit[1].query_chip_yield, lot_ids=["L04"], stations=["T02"], include_plot=False)
    dies = chip_data.first_pass(chip_data.load_clean(paths.clean))
    dies = dies[(dies["lot_id"] == "L04") & (dies["station"] == "T02")]
    assert out["data"]["overall"]["dies"] == len(dies)
    assert out["data"]["overall"]["fpy"] == pytest.approx(dies["tester_pass"].mean())


def test_chip_yield_unknown_lot_lists_the_available_ones(kit):
    out = call(kit[1].query_chip_yield, lot_ids=["L99"])
    assert out["status"] == "error"
    assert "L01" in out["summary"] and "T01" in out["summary"]


def test_chip_hotspots_finds_l04_t02_site3_and_the_l07_process_shift(kit):
    out = call(kit[1].diagnose_chip_hotspots, include_plot=False)
    top = out["data"]["suspects"][0]
    assert (top["lot_id"], top["station"], top["site"]) == ("L04", "T02", 3)
    assert top["top_test"].startswith("CONT_")
    assert top["hypothesis"]  # 假设由代码按指纹生成，且只是待验证线索
    assert {r["lot_id"] for r in out["data"]["lot_process_shift"]} == {"L07"}


def test_chip_wafer_section_flags_l03_w07(kit):
    out = call(kit[1].analyze_chip_wafer_pat_efficiency, section="wafer", include_plot=False)
    pick = out["data"]["wafer"]["selected_wafer"]
    assert (pick["lot_id"], pick["wafer_id"]) == ("L03", "07")
    assert pick["flagged"] is True
    assert "L03 W07" in out["summary"]


def test_chip_wafer_id_is_zero_padded_and_requires_a_lot(kit):
    ok = call(kit[1].analyze_chip_wafer_pat_efficiency, section="wafer", lot_id="L03", wafer_id="7")
    assert ok["data"]["wafer"]["selected_wafer"]["wafer_id"] == "07"
    bad = call(kit[1].analyze_chip_wafer_pat_efficiency, section="wafer", wafer_id="7")
    assert bad["status"] == "error" and "lot_id" in bad["summary"]


def test_chip_pat_section_uses_truth_only_when_available(kit):
    out = call(kit[1].analyze_chip_wafer_pat_efficiency, section="pat", include_plot=False)
    pat = out["data"]["pat"]
    assert pat["residual"]["flagged"] > pat["static_k6"]["flagged"]
    assert pat["residual"]["precision"] > 0.5
    assert out["provenance"]["scope"]["truth_loaded"] is True
    assert any("truth" in c for c in out["provenance"]["caveats"])  # 仅模拟数据可得，必须声明


def test_chip_efficiency_section_reports_order_and_drop_what_if(kit):
    out = call(kit[1].analyze_chip_wafer_pat_efficiency, section="efficiency", include_plot=False)
    eff = out["data"]["efficiency"]
    assert 0 < eff["order_optimization"]["saving"] < 0.1
    assert all("new_escapes" in what_if for what_if in eff["drop_what_if"])
    unknown = call(
        kit[1].analyze_chip_wafer_pat_efficiency,
        section="efficiency",
        drop_candidates=["NOPE"],
    )
    assert unknown["status"] == "error" and "NOPE" in unknown["summary"]


def test_chip_invalid_section_is_rejected(kit):
    out = call(kit[1].analyze_chip_wafer_pat_efficiency, section="everything")
    assert out["status"] == "error"


# ---------------------------------------------------------------------------
# QPSK
# ---------------------------------------------------------------------------


def test_qpsk_baseline_explains_zero_and_single_error_points(kit):
    out = call(kit[2].query_qpsk_ber_baseline, include_plot=False)
    notes = "\n".join(out["data"]["notes"])
    assert "11 dB 零误码" in notes and "95% 置信" in notes
    assert "12 dB 仅 1 个误码" in notes
    assert len(out["data"]["rows"]) == 13


def test_qpsk_baseline_range_filter(kit):
    out = call(kit[2].query_qpsk_ber_baseline, eb_n0_min=4, eb_n0_max=6, include_plot=False)
    assert [r["eb_n0_db"] for r in out["data"]["rows"]] == [4, 5, 6]
    empty = call(kit[2].query_qpsk_ber_baseline, eb_n0_min=20, eb_n0_max=30)
    assert empty["status"] == "error"


def test_qpsk_doubling_noise_shifts_the_curve_right_by_about_3db(kit):
    out = call(
        kit[2].run_qpsk_simulation, bits_per_point=100_000, noise_scale=2.0, include_plot=False
    )
    assert out["data"]["expected_right_shift_db"] == pytest.approx(3.0103, abs=1e-3)
    mid = [r for r in out["data"]["rows"] if 2 <= r["eb_n0_db"] <= 6]
    for row in mid:  # 误码数在 1e3 量级，相对波动约 3%，放宽到 15%
        assert row["simulated_ber"] == pytest.approx(row["theory_ber_at_shifted_snr"], rel=0.15)
        assert row["simulated_ber"] > 1.5 * row["theory_ber"]  # 明显比标称曲线差


def test_qpsk_simulation_is_reproducible_and_matches_the_pure_function(kit):
    a = call(kit[2].run_qpsk_simulation, bits_per_point=8_000, seed=11, include_plot=False)
    b = call(kit[2].run_qpsk_simulation, bits_per_point=8_000, seed=11, include_plot=False)
    expected = qpsk.simulate_qpsk(8_000, 11)
    assert a["data"]["rows"] == b["data"]["rows"]
    assert [r["bit_errors"] for r in a["data"]["rows"]] == expected["bit_errors"].tolist()


@pytest.mark.parametrize(
    "kwargs",
    [{"bits_per_point": 3}, {"bits_per_point": 0}, {"bits_per_point": 2_000_000}, {"seed": -1}]
    + [{"noise_scale": 0}, {"noise_scale": -1.0}],
)
def test_qpsk_simulation_rejects_bad_parameters(kit, kwargs):
    out = call(kit[2].run_qpsk_simulation, include_plot=False, **kwargs)
    assert out["status"] == "error"


# ---------------------------------------------------------------------------
# 产物隔离、错误处理、记录
# ---------------------------------------------------------------------------


def run_everything_with_plots(kit) -> list[dict]:
    aoi, chip, qpsk_tools, _ = kit
    fns = [
        aoi.query_aoi_overview,
        aoi.diagnose_aoi_anomalies,
        aoi.inspect_aoi_review_model,
        chip.query_chip_yield,
        chip.diagnose_chip_hotspots,
        chip.analyze_chip_wafer_pat_efficiency,
        qpsk_tools.query_qpsk_ber_baseline,
        qpsk_tools.run_qpsk_simulation,
    ]
    return [call(fn) for fn in fns]


def test_figures_land_in_the_run_directory_and_never_touch_other_reports(kit, agent_root, tmp_path):
    before = {name: snapshot(agent_root / "reports" / name) for name in PROTECTED}
    assert all(before.values())  # 夹具里这三个目录都有产物，下面的“没变”才有意义
    outputs = run_everything_with_plots(kit)
    history = kit[3]

    figures = [f for out in outputs for f in out["figures"]]
    assert len(figures) >= 14
    run_dir = (tmp_path / history.run_id).resolve()
    for fig in figures:
        path = Path(fig["path"])
        resolved = path if path.is_absolute() else agent_root / path
        assert resolved.is_file() and resolved.suffix == ".png", fig
        assert run_dir in resolved.resolve().parents, fig
    assert {name: snapshot(agent_root / "reports" / name) for name in PROTECTED} == before


def test_default_output_root_is_reports_agent_under_the_root(agent_root, monkeypatch):
    monkeypatch.setenv("AOI_ROOT", str(agent_root))
    history = History()
    out = call(AoiTools(history).query_aoi_overview)
    path = out["figures"][0]["path"]
    assert path.startswith(f"reports/agent/{history.run_id}/")
    assert (agent_root / path).is_file()


def test_same_tool_twice_in_one_run_does_not_overwrite_figures(kit):
    first = call(kit[0].query_aoi_overview)["figures"]
    second = call(kit[0].query_aoi_overview)["figures"]
    assert {f["path"] for f in first}.isdisjoint({f["path"] for f in second})


def test_include_plot_false_creates_no_files(kit, tmp_path):
    out = call(kit[1].query_chip_yield, include_plot=False)
    assert out["figures"] == []
    assert not any(tmp_path.iterdir())


def test_history_collects_every_envelope_in_call_order(kit):
    aoi, chip, _, history = kit
    call(aoi.query_aoi_overview, include_plot=False)
    call(chip.query_chip_yield, lot_ids=["L99"])  # 失败的调用也要留痕
    assert [h["tool"] for h in history] == ["query_aoi_overview", "query_chip_yield"]
    assert [h["status"] for h in history] == ["ok", "error"]


def test_history_begin_starts_a_new_run(kit):
    aoi, _, _, history = kit
    call(aoi.query_aoi_overview, include_plot=False)
    old = history.run_id
    history.begin()
    assert not history and history.run_id != old
    history.begin("")
    assert history.run_id == ""  # 巡检用：图片直接平铺


def test_bad_arguments_become_error_envelopes_instead_of_exceptions(kit):
    out = call(kit[0].query_aoi_overview, start_date="not-a-date")
    assert out["status"] == "error" and "YYYY-MM-DD" in out["summary"]
    empty = call(kit[0].query_aoi_overview, start_date="2030-01-01")
    assert empty["status"] == "error" and "2026-10-01" in empty["summary"]  # 提示可用日期范围


def test_unexpected_exceptions_are_contained_and_named(kit, monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("磁盘坏了")

    monkeypatch.setattr(tools_module.aoi_data, "first_pass", boom)
    out = call(kit[0].query_aoi_overview)
    assert out["status"] == "error" and "RuntimeError" in out["summary"]
    assert kit[3][-1]["status"] == "error"


@pytest.mark.parametrize(
    ("cls", "method", "command"),
    [
        (AoiTools, "query_aoi_overview", "aoi.pipeline"),
        (AoiTools, "diagnose_aoi_anomalies", "aoi.pipeline"),
        (AoiTools, "inspect_aoi_review_model", "aoi.pipeline"),
        (ChipTestTools, "query_chip_yield", "chiptest.pipeline"),
        (ChipTestTools, "diagnose_chip_hotspots", "chiptest.pipeline"),
        (ChipTestTools, "analyze_chip_wafer_pat_efficiency", "chiptest.pipeline"),
        (QpskTools, "query_qpsk_ber_baseline", "qpsk.pipeline"),
    ],
)
def test_missing_data_tells_the_user_which_command_to_run(
    cls, method, command, tmp_path, monkeypatch
):
    monkeypatch.setenv("AOI_ROOT", str(tmp_path))
    out = call(getattr(cls(History(), tmp_path / "out"), method))
    assert out["status"] == "error"
    assert f"uv run python -m {command}" in out["summary"]
    assert out["figures"] == [] and not (tmp_path / "out").exists()


def test_cache_follows_file_mtime(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a")
    builds = []

    def build():
        builds.append(1)
        return len(builds)

    assert tools_module._cached("k", path, build) == tools_module._cached("k", path, build) == 1
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    assert tools_module._cached("k", path, build) == 2  # 数据文件被流水线刷新后自动重算


# ---------------------------------------------------------------------------
# provenance.py：信封序列化与配置快速失败
# ---------------------------------------------------------------------------


def test_envelope_json_has_no_nan_and_survives_a_round_trip():
    table = pd.DataFrame({"fpr": [0.1, float("nan")], "day": pd.to_datetime(["2026-10-14", None])})
    env = ToolEnvelope.ok("t", "摘要", {"rows": table, "x": float("inf")}, [], {})
    text = env.to_json()
    assert "NaN" not in text and "Infinity" not in text  # 严格 JSON，前端和模型都能解析
    assert json.loads(text)["data"] == {
        "rows": [{"fpr": 0.1, "day": "2026-10-14"}, {"fpr": None, "day": None}],
        "x": None,
    }


def test_load_yaml_expands_env_and_fails_fast_when_a_variable_is_missing(tmp_path, monkeypatch):
    config = tmp_path / "c.yaml"
    config.write_text("key: ${MQE_TEST_KEY}\nnested:\n  - a-${MQE_TEST_KEY}\n")
    monkeypatch.delenv("MQE_TEST_KEY", raising=False)
    with pytest.raises(ConfigError, match="MQE_TEST_KEY"):
        load_yaml(config)
    monkeypatch.setenv("MQE_TEST_KEY", "")  # 空串和没设置一样：密钥缺失不能静默变成空
    with pytest.raises(ConfigError, match="MQE_TEST_KEY"):
        load_yaml(config)
    monkeypatch.setenv("MQE_TEST_KEY", "v")
    assert load_yaml(config) == {"key": "v", "nested": ["a-v"]}


def test_load_yaml_rejects_missing_file_and_non_mapping(tmp_path):
    with pytest.raises(ConfigError, match="不存在"):
        load_yaml(tmp_path / "nope.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n- 2\n")
    with pytest.raises(ConfigError, match="顶层"):
        load_yaml(bad)


def test_mailbox_numeric_names_stay_strings_and_empty_passkey_is_rejected(tmp_path, monkeypatch):
    template = (
        "mailboxes:\n"
        "  - name: 163\n"
        "    address: a@163.com\n"
        "    smtp:\n"
        "      host: smtp.163.com\n"
        "      port: 465\n"
        "      use_ssl: true\n"
        "      passkey: {passkey}\n"
    )
    config = tmp_path / "m.yaml"
    monkeypatch.setenv("MQE_PASSKEY", "secret")
    config.write_text(template.format(passkey="${MQE_PASSKEY}"))
    box = load_mailbox(config)
    assert (box.name, box.port, box.use_ssl, box.passkey) == (
        "163",
        465,
        True,
        "secret",
    )  # 163 不是 int
    config.write_text(template.format(passkey='""'))
    with pytest.raises(ConfigError, match="passkey"):
        load_mailbox(config)


def test_the_shipped_example_config_files_are_valid_yaml():
    root = Path(__file__).resolve().parents[1]
    rules = load_yaml(root / "config" / "patrol_rules.yaml")
    assert rules["aoi"]["machine_day_fpr"]["min_fpr"] > 0
    example = yaml.safe_load((root / "config" / "mailboxes.example.yaml").read_text())
    assert example["mailboxes"]
