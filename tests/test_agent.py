"""Agno 智能体组装与 CLI：用本地假 OpenAI 端点驱动真实的 Agent，不需要 API Key。"""

import builtins
from pathlib import Path

import pytest
from fake_openai import FakeOpenAI, final, tool_calls

from mqe_agent import agent as agent_module
from mqe_agent.agent import (
    Answer,
    ask,
    build_model,
    create_agent,
    provenance_rows,
    report_markdown,
    report_prompt,
)
from mqe_agent.provenance import ConfigError

EIGHT_TOOLS = {
    "query_aoi_overview",
    "diagnose_aoi_anomalies",
    "inspect_aoi_review_model",
    "query_chip_yield",
    "diagnose_chip_hotspots",
    "analyze_chip_wafer_pat_efficiency",
    "query_qpsk_ber_baseline",
    "run_qpsk_simulation",
}
SKILL_TOOLS = {"get_skill_instructions", "get_skill_reference", "get_skill_script"}


@pytest.fixture
def fake_env(monkeypatch):
    """起一个假端点，并把环境变量指向它；用例通过 fake.script 追加回复。"""
    with FakeOpenAI([]) as fake:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_API_BASE", fake.base_url)
        monkeypatch.setenv("OPENAI_MODEL", "fake-model")
        yield fake


# ---------------------------------------------------------------------------
# 模型与 Agent 组装
# ---------------------------------------------------------------------------


def test_build_model_fails_fast_without_an_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match=".env.example"):
        build_model()
    monkeypatch.setenv("OPENAI_API_KEY", "   ")
    with pytest.raises(ConfigError):
        build_model()


def test_build_model_reads_the_environment_and_keeps_the_system_role(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_BASE", "https://example.test/v1")
    monkeypatch.setenv("OPENAI_MODEL", "glm-x")
    model = build_model()
    assert (model.id, model.base_url) == ("glm-x", "https://example.test/v1")
    assert model.role_map["system"] == "system"  # 智谱 / DeepSeek 不认识 developer 角色


def test_create_agent_mounts_eight_tools_skills_and_the_no_mental_math_rule(fake_env):
    agent, history = create_agent()
    names = {name for toolkit in agent.tools for name in toolkit.functions}
    assert names == EIGHT_TOOLS
    assert {t.name for t in agent.tools} == {"aoi_tools", "chiptest_tools", "qpsk_tools"}
    assert all(t.history is history for t in agent.tools)  # 三个工具箱共享同一份调用记录
    assert agent.telemetry is False
    assert "严禁心算" in "\n".join(agent.instructions)


# ---------------------------------------------------------------------------
# 一轮对话：思考过程、工具记录、多轮上下文
# ---------------------------------------------------------------------------


def test_ask_collects_text_reasoning_and_only_this_rounds_tool_calls(fake_env, patrol_root):
    fake_env.script += [
        tool_calls(("query_aoi_overview", {"start_date": "2026-10-14", "end_date": "2026-10-14"})),
        final("10-14 误报占比偏高。", reasoning="先查概览再下结论"),
        final("M04 同日较低。"),
    ]
    agent, history = create_agent()

    first = ask(agent, history, "10-14 号情况如何")
    assert isinstance(first, Answer)
    assert first.text == "10-14 误报占比偏高。" and first.reasoning == "先查概览再下结论"
    assert [c["tool"] for c in first.calls] == ["query_aoi_overview"]
    assert len(first.figures) == 2
    assert all(
        (patrol_root / f["path"]).is_file()
        and f["path"].startswith(f"reports/agent/{first.run_id}/")
        for f in first.figures
    )

    second = ask(agent, history, "那 M04 呢")
    assert second.calls == [] and second.run_id != first.run_id  # 上一轮的图和溯源不会串进来
    messages = fake_env.requests[-1]["messages"]
    assert any(m["role"] == "user" and m["content"] == "10-14 号情况如何" for m in messages)
    assert messages[-1] == {"role": "user", "content": "那 M04 呢"}  # 多轮：上一轮已带进上下文


def test_a_failing_tool_does_not_break_the_round(fake_env, patrol_root):
    fake_env.script += [
        tool_calls(("query_chip_yield", {"lot_ids": ["L99"]})),
        final("没有 L99 这个 Lot，可用的是 L01~L08。"),
    ]
    agent, history = create_agent()
    answer = ask(agent, history, "L99 的良率")
    assert answer.calls[0]["status"] == "error" and "L01" in answer.calls[0]["summary"]
    assert "L99" in answer.text


# ---------------------------------------------------------------------------
# 溯源展示与报告
# ---------------------------------------------------------------------------


@pytest.fixture
def one_round(fake_env, patrol_root):
    fake_env.script += [
        tool_calls(
            ("query_aoi_overview", {"start_date": "2026-10-14", "end_date": "2026-10-14"}),
            ("query_chip_yield", {"lot_ids": ["L99"]}),
            ("run_qpsk_simulation", {"bits_per_point": 2000}),
        ),
        final("# 日报\n结论"),
    ]
    agent, history = create_agent()
    return ask(agent, history, "日报"), patrol_root


def test_provenance_rows_never_contain_none_and_failed_calls_get_a_row(one_round):
    answer, _ = one_round
    rows = provenance_rows(answer.calls)
    assert [r["工具"] for r in rows] == [
        "query_aoi_overview",
        "query_chip_yield",
        "run_qpsk_simulation",
    ]
    assert all(isinstance(v, str) for r in rows for v in r.values())
    assert not any("None" in v or "nan" in v.lower() for r in rows for v in r.values())
    assert rows[1]["数据文件"] == "-" and "调用失败" in rows[1]["边界提示"]
    assert "aoi_clean.csv" in rows[0]["数据文件"] and "/" in rows[0]["行数（用/总）"]
    assert "bits_per_point=2000" in rows[2]["范围"]


def test_report_markdown_links_figures_relatively_and_appends_provenance(one_round):
    answer, root = one_round
    md_dir = root / "reports" / "agent" / answer.run_id
    text = report_markdown(answer.text, answer.calls, root, md_dir)
    assert text.startswith("# 日报") and "## 数据与口径溯源（代码生成）" in text
    assert "![每日误报量与良品误报率](aoi_daily_false_positives.png)" in text
    assert "调用失败" in text  # 失败的调用也体现在溯源里
    other = report_markdown(answer.text, answer.calls, root, root / "reports" / "patrol")
    assert f"(../agent/{answer.run_id}/aoi_daily_false_positives.png)" in other


def test_report_markdown_without_tool_calls_has_no_empty_provenance_heading(tmp_path):
    text = report_markdown("只有正文", [], tmp_path, tmp_path)
    assert text.strip() == "只有正文" and "溯源" not in text


def test_report_prompt_requires_the_arguments_it_cannot_guess():
    assert "2026-10-14" in report_prompt("daily", date="2026-10-14")
    weekly = report_prompt(
        "weekly", start="2026-10-12", end="2026-10-18", target="chiptest L01:L08"
    )
    assert "2026-10-12" in weekly and "chiptest L01:L08" in weekly and "weekly-report" in weekly
    assert "chiptest L04 T02" in report_prompt("anomaly", target="chiptest L04 T02")
    for kind, kwargs in [("daily", {}), ("weekly", {"start": "2026-10-12"}), ("anomaly", {})]:
        with pytest.raises(ValueError, match="--report"):
            report_prompt(kind, **kwargs)
    with pytest.raises(ValueError):
        report_prompt("monthly")


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def test_cli_single_question_prints_answer_and_figures(fake_env, patrol_root, capsys):
    fake_env.script += [
        tool_calls(("query_aoi_overview", {"start_date": "2026-10-14", "end_date": "2026-10-14"})),
        final("结论：10-14 误报升高。"),
    ]
    assert agent_module.main(["10-14", "误报情况"]) == 0
    out = capsys.readouterr().out
    assert "结论：10-14 误报升高。" in out and "图表：" in out and "reports/agent/" in out


def test_cli_report_saves_markdown_next_to_its_figures(fake_env, patrol_root, capsys):
    fake_env.script += [
        tool_calls(("query_aoi_overview", {"start_date": "2026-10-14", "end_date": "2026-10-14"})),
        final("# AOI 日报\n结论"),
    ]
    assert agent_module.main(["--report", "daily", "--date", "2026-10-14"]) == 0
    saved = capsys.readouterr().out.split("报告已保存：")[1].strip()
    report = patrol_root / saved
    assert saved.endswith("daily_report.md") and report.is_file()
    text = report.read_text(encoding="utf-8")
    assert "# AOI 日报" in text and "数据与口径溯源（代码生成）" in text
    assert (report.parent / "aoi_daily_false_positives.png").is_file()


def test_cli_without_a_key_exits_2_with_instructions(patrol_root, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert agent_module.main(["你好"]) == 2
    assert ".env" in capsys.readouterr().err


def test_cli_report_with_missing_arguments_is_a_usage_error(patrol_root, capsys):
    with pytest.raises(SystemExit) as exc:
        agent_module.main(["--report", "daily"])
    assert exc.value.code == 2
    assert "--date" in capsys.readouterr().err


def test_cli_reports_llm_failures_without_a_traceback(fake_env, patrol_root, capsys):
    assert agent_module.main(["你好"]) == 1  # 假端点脚本已空：返回 500
    err = capsys.readouterr().err
    assert "调用大模型失败" in err and "Traceback" not in err


def test_ask_raises_when_agno_swallows_a_provider_error_into_the_result(fake_env, patrol_root):
    agent, history = create_agent()  # 脚本为空 → 端点返回 500；Agno 不抛异常，只标记 status=error
    with pytest.raises(RuntimeError, match="模型调用失败") as exc:
        ask(agent, history, "你好")
    assert "<" not in str(exc.value) and "fake script exhausted" in str(
        exc.value
    )  # HTML 标签已去掉


def test_cli_repl_keeps_one_agent_across_turns_and_exits_on_command(
    fake_env, patrol_root, monkeypatch, capsys
):
    fake_env.script += [final("第一轮"), final("第二轮")]
    lines = iter(["你好", "继续", "exit"])
    monkeypatch.setattr(builtins, "input", lambda _="": next(lines))
    assert agent_module.main([]) == 0
    out = capsys.readouterr().out
    assert "第一轮" in out and "第二轮" in out
    assert any(
        m["content"] == "你好" for m in fake_env.requests[1]["messages"] if m["role"] == "user"
    )


def test_skills_directory_is_inside_the_repo():
    assert Path(agent_module.SKILLS_DIR, "engineering-reporting", "SKILL.md").is_file()
