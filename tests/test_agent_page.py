"""pages/5_智能助手与巡检.py：用 AppTest 验证两个 Tab 在有数据 / 缺数据 / 无巡检记录 / 有模型时的行为。

AppTest 只能证明脚本不抛异常、关键元素存在；排版是否错乱要起真实服务看截图（见 README 的核验记录）。
"""

import json

import pandas as pd
import pytest
import streamlit as st
from fake_openai import FakeOpenAI, final, tool_calls
from streamlit.testing.v1 import AppTest

from aoi.paths import PROJECT_ROOT

PAGE = str(PROJECT_ROOT / "pages" / "5_智能助手与巡检.py")
TIMEOUT = 90


@pytest.fixture(autouse=True)
def _fresh_agent_cache():
    """页面里的 get_agent 用 cache_resource 缓存了智能体；用例之间必须清掉，否则会复用上一个用例的假端点。"""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


@pytest.fixture
def no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def with_fake_model(monkeypatch):
    with FakeOpenAI([]) as fake:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_API_BASE", fake.base_url)
        monkeypatch.setenv("OPENAI_MODEL", "fake-model")
        yield fake


def open_page() -> AppTest:
    return AppTest.from_file(PAGE, default_timeout=TIMEOUT).run()


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def texts(elements) -> str:
    return "\n".join(str(e.value) for e in elements)


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------


def test_renders_with_data_but_no_runs_and_no_key(patrol_root, no_key):
    at = open_page()
    assert not at.exception, [e.value for e in at.exception]
    assert [t.label for t in at.tabs] == ["💬 智能问答与报告", "🚨 自动巡检回放"]
    assert "OPENAI_API_KEY" in texts(at.warning)  # 没配 Key：提示怎么配，而不是报错
    assert at.chat_input[0].disabled
    assert all(b.disabled for b in at.button if b.label.startswith("生成"))
    assert "还没有巡检记录" in texts(at.info)
    assert not at.dataframe  # 没有记录就没有时间线表
    assert at.checkbox[0].value is True and at.checkbox[0].disabled  # 无 Key 只能跑确定性规则


def test_renders_without_any_data_and_points_to_the_pipeline_command(tmp_path, monkeypatch, no_key):
    monkeypatch.setenv("AOI_ROOT", str(tmp_path))
    at = open_page()
    assert not at.exception
    assert "aoi.pipeline" in texts(at.error)
    assert button(at, "立即执行巡检").disabled
    at.radio[0].set_value("ChipTest（按 Lot）").run()
    assert not at.exception and "chiptest.pipeline" in texts(at.error)


def test_existing_runs_are_shown_as_a_timeline_without_none(patrol_root, no_key):
    from mqe_agent import patrol

    for scope in ("aoi:2026-10-13", "aoi:2026-10-14", "aoi:2026-10-14"):
        patrol.run_scope(scope, use_llm=False)
    at = open_page()
    assert not at.exception
    timeline: pd.DataFrame = at.dataframe[0].value
    assert list(timeline["状态"]) == ["重复抑制（已报过）", "已告警", "正常"]  # 新的在前
    assert list(timeline["LLM 调用"]) == ["否", "否", "否"]
    assert not timeline.isna().any().any() and "None" not in timeline.to_string()
    assert timeline["简报"].tolist()[0] == "-"  # 没有简报的行显示 "-"
    assert "aoi.machine_day_fpr:M03@2026-10-14" in list(at.table[0].value["对象"])


# ---------------------------------------------------------------------------
# Tab 2：巡检回放（无需 Key）
# ---------------------------------------------------------------------------


def test_running_the_patrol_twice_alerts_then_suppresses(patrol_root, no_key):
    at = open_page()
    button(at, "立即执行巡检").click().run()
    assert not at.exception
    assert "已告警" in texts(at.warning) and "调用大模型：否" in texts(at.warning)
    assert len(at.dataframe[0].value) == 1
    assert (patrol_root / "reports/patrol/aoi_2026-10-14_alert.md").is_file()
    assert any("aoi_2026-10-14" in e.label or "aoi:2026-10-14" in e.label for e in at.expander)
    # 规则级简报自带的异常表与上方 st.table 重复：页面只留一张；简报文件本身仍是完整的
    shown = "\n".join(m.value for m in at.markdown)
    assert "巡检告警：aoi:2026-10-14" in shown and "| 规则 | 对象 | 说明 |" not in shown
    assert (
        "| 规则 | 对象 | 说明 |"
        in (patrol_root / "reports/patrol/aoi_2026-10-14_alert.md").read_text()
    )
    assert "溯源" not in shown.split("巡检告警：")[1]  # 没有工具调用就没有空的溯源标题

    button(at, "立即执行巡检").click().run()
    assert "重复抑制" in texts(at.info)
    assert len(at.dataframe[0].value) == 2

    at.checkbox[1].check()  # 忽略去重
    button(at, "立即执行巡检").click().run()
    assert "已告警" in texts(at.warning)


def test_a_healthy_day_is_a_quiet_success(patrol_root, no_key):
    at = open_page()
    at.date_input[0].set_value(pd.Timestamp("2026-10-12").date()).run()
    button(at, "立即执行巡检").click().run()
    assert not at.exception
    assert "正常" in texts(at.success) and "调用大模型：否" in texts(at.success)
    assert "目前所有巡检都正常" in texts(at.caption)


def test_chiptest_patrol_by_lot(patrol_root, no_key):
    at = open_page()
    at.radio[0].set_value("ChipTest（按 Lot）").run()
    assert at.selectbox[0].value == "L04"
    button(at, "立即执行巡检").click().run()
    assert not at.exception and "chiptest:L04" in texts(at.warning)
    run = json.loads((patrol_root / "reports/patrol/runs.jsonl").read_text().splitlines()[-1])
    assert run["new_keys"] == ["chiptest.hotspot:L04/T02/site3"]


# ---------------------------------------------------------------------------
# Tab 1：对话（假的 OpenAI 端点驱动真实 Agent）
# ---------------------------------------------------------------------------


def test_chat_round_shows_reasoning_figures_and_provenance(patrol_root, with_fake_model):
    with_fake_model.script += [
        tool_calls(("query_aoi_overview", {"start_date": "2026-10-14", "end_date": "2026-10-14"})),
        final("10-14 报警误报占比偏高，见图。", reasoning="先查概览"),
    ]
    at = open_page()
    assert not at.warning and not at.chat_input[0].disabled
    at.chat_input[0].set_value("10-14 情况如何").run()
    assert not at.exception, [e.value for e in at.exception]

    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "10-14 报警误报占比偏高" in texts(at.chat_message[1].markdown)
    labels = [e.label for e in at.expander]
    assert "思考过程" in labels and "数据与口径溯源（代码硬生成）" in labels
    provenance = at.table[0].value
    assert list(provenance.index) == ["query_aoi_overview"]
    assert "aoi_clean.csv" in provenance.iloc[0]["数据文件"]
    assert "None" not in provenance.to_string()
    images = at.get("image")
    assert len(images) == 2  # 每日误报图 + 各机台 FPR 图（每行两张，各占一列）

    # 第二个问题：上一轮的消息还在，session_state 在脚本重跑间保留了对话
    with_fake_model.script += [final("M04 同日较低。")]
    at.chat_input[0].set_value("那 M04 呢").run()
    assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]


def test_quick_button_sends_its_canned_prompt(patrol_root, with_fake_model):
    with_fake_model.script += [final("# 日报\n结论")]
    at = open_page()
    button(at, "生成 10-14 AOI 日报").click().run()
    assert not at.exception
    assert "2026-10-14 的 AOI 日报" in texts(at.chat_message[0].markdown)
    assert "# 日报\n结论" in texts(at.chat_message[1].markdown)


def test_chat_failure_is_shown_as_an_error_and_not_saved(patrol_root, with_fake_model):
    at = open_page()  # 脚本为空：假端点返回 500
    at.chat_input[0].set_value("你好").run()
    assert not at.exception
    assert "调用大模型失败" in texts(at.error)
    assert at.session_state["messages"] == []  # 失败的一轮不留在对话里


def test_clearing_the_chat_resets_messages_and_agent_memory(patrol_root, with_fake_model):
    with_fake_model.script += [final("第一轮")]
    at = open_page()
    at.chat_input[0].set_value("你好").run()
    assert len(at.session_state["messages"]) == 2
    button(at, "清空对话").click().run()
    assert at.session_state["messages"] == [] and not at.chat_message
