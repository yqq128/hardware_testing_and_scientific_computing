"""主动巡检：健康日 0 次 LLM、异常日检出并唤醒 Agent、重复抑制、回放不偷看未来、降级与邮件。

默认数据里的故事（scripts/generate_data.py、generate_chip_data.py 注入）：
AOI：10-14 M03 光源衰减；10-27 B081 整批反光（M05/M06 同时升高）。
ChipTest：L03 W07 划伤；L04 T02 site3 接触不良；L05 起 T01 时序偏移；L06 T03 噪声；L07 整批工艺偏移。
"""

import json
import smtplib
from types import SimpleNamespace

import pytest
import yaml
from agno.skills import LocalSkills
from fake_openai import FakeOpenAI, final, tool_calls

from aoi.paths import Paths
from mqe_agent import patrol
from mqe_agent.agent import SKILLS_DIR
from mqe_agent.provenance import ConfigError
from mqe_agent.tools import AoiTools, History, ToolError, load_aoi


def no_agent(**_):
    raise AssertionError("这个场景不应该创建 Agent（更不应该调用大模型）")


def scripted_factory(prompts: list[str], text: str = "# 🚨 告警卡\n见图：下钻图"):
    """替身 Agent：不调大模型，但调用真实的下钻工具，所以图片和溯源记录都是真的。"""

    def factory(*, output_root):
        history = History()
        aoi = AoiTools(history, output_root)

        class Agent:
            def run(self, prompt):
                prompts.append(prompt)
                aoi.diagnose_aoi_anomalies(machine_id="M03", day="2026-10-14")
                return SimpleNamespace(content=text, reasoning_content=None)

        return Agent(), history

    return factory


def keys(record: dict) -> list[str]:
    return [a["dedup_key"] for a in record["anomalies"]]


# ---------------------------------------------------------------------------
# Skills 与规则配置
# ---------------------------------------------------------------------------


def test_report_skill_loads_with_all_four_templates():
    (skill,) = LocalSkills(str(SKILLS_DIR)).load()  # 默认 validate=True，格式有误会在这里抛异常
    assert skill.name == "engineering-reporting"
    assert sorted(skill.references) == [
        "anomaly-brief.md",
        "daily-report.md",
        "patrol-alert.md",
        "weekly-report.md",
    ]


def test_shipped_rules_load_and_have_the_expected_domains():
    rules = patrol.load_rules()
    assert set(rules) == {"aoi", "chiptest"}  # qpsk 是静态仿真，不巡检


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r["aoi"]["machine_day_fpr"].update(min_fpR=0.1), "未知的键"),
        (lambda r: r["aoi"]["machine_day_fpr"].pop("min_fpr"), "缺少"),
        (lambda r: r["aoi"]["machine_day_fpr"].update(min_fpr="10%"), "应是数字"),
        (lambda r: r["aoi"]["machine_day_fpr"].update(enabled="yes"), "true/false"),
        (lambda r: r["chiptest"].pop("wafer_cluster"), "缺少"),
        (lambda r: r.update(qpsk={}), "未知的键"),
    ],
)
def test_malformed_rules_fail_fast_with_a_pointer_to_the_key(edit, message, tmp_path):
    rules = yaml.safe_load(patrol.RULES_PATH.read_text())
    edit(rules)
    bad = tmp_path / "rules.yaml"
    bad.write_text(yaml.safe_dump(rules))
    with pytest.raises(ConfigError, match=message):
        patrol.load_rules(bad)


# ---------------------------------------------------------------------------
# AOI：健康日静默，异常日报警，不偷看未来
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("day", ["2026-10-12", "2026-10-13"])
def test_healthy_days_are_silent_and_never_touch_the_llm(day, patrol_root):
    record = patrol.run_scope(f"aoi:{day}", agent_factory=no_agent)
    assert record["status"] == "ok"
    assert record["llm_invoked"] is False
    assert record["anomalies"] == [] and record["new_keys"] == []
    assert record["brief_path"] is None and record["figures"] == []
    assert not (patrol_root / "reports" / "patrol" / f"aoi_{day}_alert.md").exists()


def test_anomalous_day_detects_m03_wakes_the_agent_once_and_writes_the_brief(patrol_root):
    prompts: list[str] = []
    record = patrol.run_scope("aoi:2026-10-14", agent_factory=scripted_factory(prompts))

    assert keys(record) == ["aoi.machine_day_fpr:M03@2026-10-14"]
    assert record["status"] == "alerted" and record["llm_invoked"] is True
    assert record["new_keys"] == keys(record)
    anomaly = record["anomalies"][0]
    assert anomaly["observed_fpr"] == pytest.approx(0.1454, abs=1e-3)
    assert anomaly["peer_fpr"] == pytest.approx(0.0571, abs=1e-3)

    # Agent 收到的是规则判定的事实，不是让它重新判断
    assert len(prompts) == 1
    assert "巡检异常事件" in prompts[0] and "M03" in prompts[0] and "patrol-alert" in prompts[0]

    brief = patrol_root / record["brief_path"]
    assert record["brief_path"] == "reports/patrol/aoi_2026-10-14_alert.md"
    text = brief.read_text(encoding="utf-8")
    assert (
        "告警卡" in text
        and "数据与口径溯源（代码生成）" in text
        and "diagnose_aoi_anomalies" in text
    )
    assert record["figures"] and all((patrol_root / f).is_file() for f in record["figures"])
    # 图片按范围分子目录：不同日期的同名图（如热力图）不会互相覆盖
    assert all("/figures/aoi_2026-10-14/" in f for f in record["figures"])
    assert "figures/aoi_2026-10-14/" in text  # 简报里的图片链接是相对路径，能直接预览


def test_second_run_is_suppressed_and_does_not_call_the_agent_but_force_overrides(patrol_root):
    prompts: list[str] = []
    factory = scripted_factory(prompts)
    patrol.run_scope("aoi:2026-10-14", agent_factory=factory)

    again = patrol.run_scope("aoi:2026-10-14", agent_factory=no_agent)
    assert again["status"] == "suppressed_duplicate"
    assert again["llm_invoked"] is False and again["new_keys"] == [] and again["brief_path"] is None
    assert keys(again) == ["aoi.machine_day_fpr:M03@2026-10-14"]  # 异常仍然被记录，只是不再通知

    forced = patrol.run_scope("aoi:2026-10-14", agent_factory=factory, force=True)
    assert forced["status"] == "alerted" and forced["llm_invoked"] is True
    assert len(prompts) == 2


def test_runs_jsonl_is_append_only_and_has_the_documented_fields(patrol_root):
    for day in ("2026-10-13", "2026-10-14", "2026-10-14"):
        patrol.run_scope(f"aoi:{day}", use_llm=False)
    lines = (patrol_root / "reports" / "patrol" / "runs.jsonl").read_text().splitlines()
    runs = [json.loads(line) for line in lines]
    assert [r["status"] for r in runs] == ["ok", "alerted", "suppressed_duplicate"]
    assert [r["llm_invoked"] for r in runs] == [False] * 3
    fields = {"timestamp", "scope", "status", "anomalies", "new_keys", "llm_invoked"}
    assert all(fields | {"brief_path", "figures", "duration_ms"} <= set(r) for r in runs)
    assert patrol.read_runs(patrol_root) == runs


def test_read_runs_skips_a_half_written_line(patrol_root):
    patrol.run_scope("aoi:2026-10-13", use_llm=False)
    path = patrol_root / "reports" / "patrol" / "runs.jsonl"
    path.write_text(path.read_text() + '{"scope": "aoi:2026-10-1')  # 写到一半被中断
    assert [r["scope"] for r in patrol.read_runs(patrol_root)] == ["aoi:2026-10-13"]
    assert patrol.read_runs(patrol_root / "nowhere") == []


def test_no_llm_still_produces_a_rule_level_brief(patrol_root):
    record = patrol.run_scope("aoi:2026-10-14", use_llm=False, agent_factory=no_agent)
    assert record["status"] == "alerted" and record["llm_invoked"] is False
    text = (patrol_root / record["brief_path"]).read_text(encoding="utf-8")
    assert "规则级简报" in text and "M03" in text


def test_replay_never_looks_at_future_data(patrol_root):
    clean = load_aoi(Paths(patrol_root))
    rules = patrol.load_rules()
    full = patrol.check_aoi("2026-10-14", clean, rules)
    truncated = patrol.check_aoi("2026-10-14", clean[clean["date"] <= "2026-10-14"], rules)
    assert full == truncated  # 去掉 10-14 之后的数据，结论不变


def test_cross_machine_glare_batch_is_reported_by_the_batch_rule_not_as_a_machine_fault(
    patrol_root,
):
    record = patrol.run_scope("aoi:2026-10-27", use_llm=False)
    assert keys(record) == ["aoi.batch_glare_zscore:B081@2026-10-27"]
    assert record["anomalies"][0]["z"] > 4


def test_batch_explained_by_a_machine_fault_is_not_reported_twice(patrol_root):
    record = patrol.run_scope("aoi:2026-10-14", use_llm=False)
    assert not any(
        k.startswith("aoi.batch_glare_zscore") for k in keys(record)
    )  # B041 已被 M03 解释


def test_rules_can_be_switched_off(patrol_root):
    rules = patrol.load_rules()
    rules["aoi"]["machine_day_fpr"]["enabled"] = False
    rules["aoi"]["batch_glare_zscore"]["enabled"] = False
    assert patrol.run_scope("aoi:2026-10-14", rules=rules, agent_factory=no_agent)["status"] == "ok"


def test_a_stricter_threshold_silences_the_alert(patrol_root):
    rules = patrol.load_rules()
    rules["aoi"]["machine_day_fpr"]["peer_fisher_p_max"] = 1e-6
    record = patrol.run_scope("aoi:2026-10-14", rules=rules, use_llm=False)
    assert "aoi.machine_day_fpr:M03@2026-10-14" not in keys(record)


def test_unknown_scopes_give_actionable_errors(patrol_root):
    with pytest.raises(ToolError, match="2026-10-01 ~ 2026-10-30"):
        patrol.run_scope("aoi:2030-01-01", use_llm=False)
    with pytest.raises(ToolError, match="L01"):
        patrol.run_scope("chiptest:L99", use_llm=False)
    with pytest.raises(ToolError, match="aoi:YYYY-MM-DD"):
        patrol.run_scope("qpsk:x", use_llm=False)
    assert not (patrol_root / "reports" / "patrol" / "runs.jsonl").exists()  # 失败不留脏记录


def test_missing_data_tells_how_to_generate_it(tmp_path, monkeypatch):
    monkeypatch.setenv("AOI_ROOT", str(tmp_path))
    with pytest.raises(ToolError, match="aoi.pipeline"):
        patrol.run_scope("aoi:2026-10-14", use_llm=False)
    with pytest.raises(ToolError, match="chiptest.pipeline"):
        patrol.run_scope("chiptest:L04", use_llm=False)


# ---------------------------------------------------------------------------
# ChipTest：按 Lot 巡检，故障与注入一一对应
# ---------------------------------------------------------------------------


@pytest.fixture
def chip_replay(patrol_root):
    return {
        lot: patrol.run_scope(f"chiptest:{lot}", use_llm=False)
        for lot in ("L01", "L02", "L03", "L04", "L05", "L06", "L07")
    }


def test_clean_lots_are_silent(chip_replay):
    assert [chip_replay[lot]["status"] for lot in ("L01", "L02")] == ["ok", "ok"]
    assert all(chip_replay[lot]["llm_invoked"] is False for lot in chip_replay)


def test_each_injected_chip_fault_is_found_in_its_lot(chip_replay):
    assert keys(chip_replay["L03"]) == ["chiptest.wafer_cluster:L03/W07"]
    assert keys(chip_replay["L04"]) == ["chiptest.hotspot:L04/T02/site3"]  # site 级优先于整机
    assert "chiptest.station_parametric:L05/T01/shift" in keys(chip_replay["L05"])
    assert "chiptest.station_parametric:L06/T03/noise" in keys(chip_replay["L06"])
    assert "chiptest.lot_process_shift:L07" in keys(chip_replay["L07"])


def test_process_shift_compares_with_earlier_lots_only(patrol_root):
    _, first, tests = patrol.load_chip(patrol.ChipPaths(patrol_root))
    rules = patrol.load_rules()
    full = patrol.check_chip("L07", first, tests, rules)
    truncated = patrol.check_chip("L07", first[first["lot_id"] <= "L07"], tests, rules)
    assert full == truncated  # L08 的数据不影响 L07 的结论
    assert not any(
        a["rule"] == "chiptest.lot_process_shift"
        for a in patrol.check_chip("L01", first, tests, rules)
    )


# ---------------------------------------------------------------------------
# 降级：模型不可用时告警不能丢
# ---------------------------------------------------------------------------


def test_llm_failure_degrades_to_a_rule_brief_and_still_dedups(patrol_root):
    def broken(*, output_root):
        class Agent:
            def run(self, prompt):
                raise RuntimeError("401 invalid api key")

        return Agent(), History()

    record = patrol.run_scope("aoi:2026-10-14", agent_factory=broken)
    assert record["status"] == "alerted" and record["llm_invoked"] is True
    assert "401 invalid api key" in record["llm_error"]
    assert "规则级简报" in (patrol_root / record["brief_path"]).read_text(encoding="utf-8")
    assert (
        patrol.run_scope("aoi:2026-10-14", agent_factory=no_agent)["status"]
        == "suppressed_duplicate"
    )


def test_missing_api_key_degrades_without_marking_the_llm_as_invoked(patrol_root, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    record = patrol.run_scope("aoi:2026-10-14")  # 默认工厂 create_agent → build_model → ConfigError
    assert record["llm_invoked"] is False and "OPENAI_API_KEY" in record["llm_error"]
    assert record["status"] == "alerted" and record["brief_path"]


# ---------------------------------------------------------------------------
# 真实 Agno 链路（假的 OpenAI 端点）：Skills、工具调用、图片溯源整条通
# ---------------------------------------------------------------------------


def test_real_agno_agent_reads_the_alert_template_and_drills_down(patrol_root, monkeypatch):
    script = [
        tool_calls(
            (
                "get_skill_reference",
                {"skill_name": "engineering-reporting", "reference_path": "patrol-alert.md"},
            )
        ),
        tool_calls(("diagnose_aoi_anomalies", {"machine_id": "M03", "day": "2026-10-14"})),
        final("# 🚨 告警：aoi:2026-10-14\n- 第一优先核查：M03 光源（待验证假设）"),
    ]
    with FakeOpenAI(script) as fake:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
        monkeypatch.setenv("OPENAI_API_BASE", fake.base_url)
        monkeypatch.setenv("OPENAI_MODEL", "fake-model")
        record = patrol.run_scope("aoi:2026-10-14")

    assert record["status"] == "alerted" and record["llm_invoked"] is True
    assert "llm_error" not in record
    sent_tools = {t["function"]["name"] for t in fake.requests[0]["tools"]}
    assert {
        "diagnose_aoi_anomalies",
        "get_skill_reference",
        "query_qpsk_ber_baseline",
    } <= sent_tools
    assert "巡检异常事件" in json.dumps(fake.requests[0]["messages"], ensure_ascii=False)
    template = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"][0]["content"]
    assert "主动巡检告警卡模板" in template  # 真的从 skills/ 目录读到了模板
    assert record["figures"] and all((patrol_root / f).is_file() for f in record["figures"])
    assert "第一优先核查" in (patrol_root / record["brief_path"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 邮件：只在有新告警时发，失败不影响本地简报；测试里绝不真连 SMTP
# ---------------------------------------------------------------------------


class FakeSMTP:
    sent: list = []
    fail = False

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def starttls(self):
        pass

    def login(self, user, password):
        if FakeSMTP.fail:
            raise smtplib.SMTPAuthenticationError(535, b"bad passkey")
        self.user, self.password = user, password

    def send_message(self, message):
        FakeSMTP.sent.append((self, message))


@pytest.fixture
def fake_mail(tmp_path, monkeypatch):
    FakeSMTP.sent, FakeSMTP.fail = [], False
    config = tmp_path / "mailboxes.yaml"
    config.write_text(
        "mailboxes:\n  - name: work\n    address: bot@example.com\n    display_name: MQE 巡检\n"
        "    smtp:\n      host: smtp.example.com\n      port: 465\n      use_ssl: true\n"
        "      passkey: ${MQE_TEST_PASSKEY}\n"
    )
    monkeypatch.setenv("MAILBOX_CONFIG_PATH", str(config))
    monkeypatch.setenv("MQE_TEST_PASSKEY", "secret")
    monkeypatch.setattr(smtplib, "SMTP_SSL", FakeSMTP)
    return FakeSMTP


def test_email_is_sent_only_for_new_alerts(patrol_root, fake_mail):
    healthy = patrol.run_scope("aoi:2026-10-13", use_llm=False, email_to="eng@example.com")
    assert "emailed_to" not in healthy and fake_mail.sent == []

    record = patrol.run_scope("aoi:2026-10-14", use_llm=False, email_to="eng@example.com")
    assert record["emailed_to"] == "eng@example.com"
    server, message = fake_mail.sent[0]
    assert (server.host, server.port, server.password) == ("smtp.example.com", 465, "secret")
    assert message["To"] == "eng@example.com" and "aoi:2026-10-14" in message["Subject"]
    assert "M03" in message.get_content()

    patrol.run_scope("aoi:2026-10-14", use_llm=False, email_to="eng@example.com")
    assert len(fake_mail.sent) == 1  # 重复抑制的不会再发


def test_email_failure_is_recorded_and_does_not_lose_the_local_brief(patrol_root, fake_mail):
    fake_mail.fail = True
    record = patrol.run_scope("aoi:2026-10-14", use_llm=False, email_to="eng@example.com")
    assert "SMTPAuthenticationError" in record["email_error"] and "emailed_to" not in record
    assert (patrol_root / record["brief_path"]).is_file()


def test_missing_mailbox_config_is_a_recorded_error_not_a_crash(patrol_root, monkeypatch):
    monkeypatch.setenv("MAILBOX_CONFIG_PATH", str(patrol_root / "nope.yaml"))
    record = patrol.run_scope("aoi:2026-10-14", use_llm=False, email_to="eng@example.com")
    assert "ConfigError" in record["email_error"]


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def test_cli_replay_prints_one_line_per_day(patrol_root, capsys):
    assert patrol.main(["--replay", "2026-10-12:2026-10-15", "--no-llm"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split()[0] for line in lines] == [f"aoi:2026-10-{d}" for d in (12, 13, 14, 15)]
    assert [line.split()[1] for line in lines] == ["ok", "ok", "alerted", "ok"]
    assert all("LLM=否" in line for line in lines)  # --no-llm：连异常日也不叫醒模型
    assert "reports/patrol/aoi_2026-10-14_alert.md" in lines[2]


def test_cli_replay_lots_and_single_lot(patrol_root, capsys):
    assert patrol.main(["--replay-lots", "L01:L04", "--no-llm"]) == 0
    assert [line.split()[1] for line in capsys.readouterr().out.strip().splitlines()] == [
        "ok", "ok", "alerted", "alerted",
    ]  # fmt: skip
    assert patrol.main(["--lot", "l04", "--no-llm"]) == 0
    assert "suppressed_duplicate" in capsys.readouterr().out  # 刚报过，--lot 重跑被抑制
    assert patrol.main(["--lot", "l04", "--no-llm", "--force"]) == 0
    assert "alerted" in capsys.readouterr().out


def test_cli_reports_errors_with_exit_code_2(patrol_root, capsys):
    assert patrol.main(["--as-of", "2030-01-01", "--no-llm"]) == 2
    assert "没有 2030-01-01" in capsys.readouterr().err
    assert patrol.main(["--replay-lots", "L90:L99", "--no-llm"]) == 2
    assert "可用" in capsys.readouterr().err


def test_cli_requires_exactly_one_scope_selector(patrol_root):
    with pytest.raises(SystemExit) as exc:
        patrol.main(["--no-llm"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit):
        patrol.main(["--as-of", "2026-10-14", "--lot", "L04"])
    with pytest.raises(SystemExit):
        patrol.main(["--replay", "2026-10-12"])  # 缺少 ":终点"
