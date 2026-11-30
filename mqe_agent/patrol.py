"""主动巡检（"问题找人"）：规则先行，只有出现新异常才叫醒大模型。

链路：读规则 → 用确定性代码扫描某一天（AOI）或某一批 Lot（ChipTest）→ 和 runs.jsonl 里
已报过的 dedup_key 去重 → 没有新异常就记一行心跳结束（不调 LLM）；有新异常才让 Agent 下钻出图、
写告警卡，必要时发邮件。判定"是否异常"完全由代码完成，LLM 只负责解释，所以日常静默时没有任何
调用成本，也不会因为模型心情不好而漏报或误报。

回放：数据是静态的，--as-of 把"今天"设成过去某天，只使用当天及之前的数据（不偷看未来），
就能在本地重演"日常静默 → 异常主动报警"。

  uv run python -m mqe_agent.patrol --replay 2026-10-12:2026-10-15 --no-llm
  uv run python -m mqe_agent.patrol --replay-lots L01:L08 --no-llm
"""

import argparse
import json
import os
import smtplib
import sys
import time
from collections.abc import Callable
from datetime import datetime
from email.message import EmailMessage
from email.utils import formataddr
from pathlib import Path
from typing import Any

import pandas as pd

from aoi import data as aoi_data
from aoi import diagnosis
from aoi.metrics import overall_summary
from aoi.paths import PROJECT_ROOT, Paths
from chiptest import attribution, parametric, wafer
from chiptest import data as chip_data
from chiptest.paths import ChipPaths
from mqe_agent.agent import Answer, ask, create_agent, load_env, report_markdown
from mqe_agent.provenance import ConfigError, jsonable, load_mailbox, load_yaml
from mqe_agent.tools import ToolError, load_aoi, load_chip

RULES_PATH = PROJECT_ROOT / "config" / "patrol_rules.yaml"
MAILBOX_PATH = PROJECT_ROOT / "config" / "mailboxes.yaml"

# 规则配置的"形状"：键名写错、数值写成文字都在启动时报错，而不是静默用默认值。
RULE_SCHEMA = {
    "aoi": {
        "machine_day_fpr": {"enabled": bool, "min_fpr": float, "peer_fisher_p_max": float},
        "batch_glare_zscore": {"enabled": bool, "z_threshold": float},
    },
    "chiptest": {
        "hotspot": {"enabled": bool, "p_max": float, "min_drop": float},
        "station_parametric": {
            "enabled": bool,
            "shift_sigma": float,
            "std_ratio": float,
            "p_max": float,
        },
        "lot_process_shift": {"enabled": bool, "min_sigma": float, "min_tests": int},
        "wafer_cluster": {"enabled": bool, "min_size": int},
    },
}


def _validate(schema: Any, value: Any, where: str) -> None:
    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise ConfigError(f"{where} 应是一组键值")
        if extra := sorted(set(value) - set(schema)):
            raise ConfigError(f"{where} 有未知的键 {extra}，可用：{sorted(schema)}")
        if missing := sorted(set(schema) - set(value)):
            raise ConfigError(f"{where} 缺少 {missing}")
        for key, sub in schema.items():
            _validate(sub, value[key], f"{where}.{key}")
        return
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if (schema is bool and not isinstance(value, bool)) or (schema is not bool and not is_number):
        raise ConfigError(
            f"{where} 应是{'开关 true/false' if schema is bool else '数字'}，现在是 {value!r}"
        )


def load_rules(path: Path | None = None) -> dict:
    rules = load_yaml(path or RULES_PATH)
    _validate(RULE_SCHEMA, rules, "patrol_rules")
    return rules


# ---------------------------------------------------------------------------
# 确定性规则：每条返回的异常都带 dedup_key（规则名:对象@时间），用于去重
# ---------------------------------------------------------------------------


def _anomaly(rule: str, subject: str, summary: str, **evidence) -> dict:
    return {
        "rule": rule,
        "dedup_key": f"{rule}:{subject}",
        "summary": summary,
        **jsonable(evidence),
    }


def check_aoi(day: str, clean: pd.DataFrame, rules: dict) -> list[dict]:
    """扫描 day 当天；基线和对照只用 day 及之前的数据，回放时不偷看未来。"""
    day_ts = pd.Timestamp(day).normalize()
    history = clean[clean["date"] <= day_ts]
    if not (history["date"] == day_ts).any():
        raise ToolError(
            f"AOI 数据里没有 {day_ts:%Y-%m-%d}（数据范围 {clean['date'].min():%Y-%m-%d} ~ "
            f"{clean['date'].max():%Y-%m-%d}）"
        )
    verified = aoi_data.with_reference(aoi_data.first_pass(history))
    today = verified[verified["date"] == day_ts]
    found, explained = [], set()

    cfg = rules["aoi"]["machine_day_fpr"]
    if cfg["enabled"]:
        table = diagnosis.machine_day_table(today)
        for machine in table[table["fpr"] >= cfg["min_fpr"]]["machine_id"]:
            anomaly = diagnosis.drill_down(verified, machine, day_ts)
            # 同批平行机台是对照：它们的误报率也高，说明是来料问题而不是这台机器
            if (
                anomaly.peer_good > 0
                and anomaly.fisher_p < cfg["peer_fisher_p_max"]
                and anomaly.target_fpr > anomaly.peer_fpr
            ):
                explained |= set(anomaly.batches)
                found.append(
                    _anomaly(
                        "aoi.machine_day_fpr",
                        f"{machine}@{day_ts:%Y-%m-%d}",
                        f"{machine} 当日良品误报率 {anomaly.target_fpr:.1%}，同批平行机台 "
                        f"{'/'.join(anomaly.peer_machines)} 为 {anomaly.peer_fpr:.1%}"
                        f"（Fisher p={anomaly.fisher_p:.1e}）",
                        machine=machine,
                        day=day_ts,
                        observed_fpr=anomaly.target_fpr,
                        peer_fpr=anomaly.peer_fpr,
                        fisher_p=anomaly.fisher_p,
                        batches=anomaly.batches,
                    )
                )

    cfg = rules["aoi"]["batch_glare_zscore"]
    if cfg["enabled"]:
        scores = diagnosis.batch_scores(verified, overall_summary(verified)["fpr"])
        flagged = diagnosis.flag_batches(scores, cfg["z_threshold"])
        # 只看今天出现的批次；已被"单机故障"解释的批次不重复报
        flagged = flagged[
            flagged["batch_id"].isin(today["batch_id"]) & ~flagged["batch_id"].isin(explained)
        ]
        for _, row in flagged.iterrows():
            found.append(
                _anomaly(
                    "aoi.batch_glare_zscore",
                    f"{row['batch_id']}@{day_ts:%Y-%m-%d}",
                    f"批次 {row['batch_id']} 良品误报率 {row['fpr']:.1%}，Z 分数 {row['z']:.1f}，"
                    "且不能由单台机器故障解释（疑似来料反光等共性问题）",
                    batch_id=row["batch_id"],
                    day=day_ts,
                    batch_fpr=row["fpr"],
                    z=row["z"],
                )
            )
    return found


def check_chip(lot: str, first_all: pd.DataFrame, tests: pd.DataFrame, rules: dict) -> list[dict]:
    """扫描一个 Lot。热点 / 参数 / 集群只看这个 Lot；整批偏移与此前已测的 Lot 比（不偷看后面的）。"""
    lot = lot.strip().upper()
    lots = sorted(first_all["lot_id"].unique())
    if lot not in lots:
        raise ToolError(f"芯片数据里没有 Lot {lot}，可用：{lots}")
    history = first_all[first_all["lot_id"] <= lot]
    this = history[history["lot_id"] == lot]
    cont = chip_data.continuous_tests(tests)
    cfg, found = rules["chiptest"], []

    if cfg["hotspot"]["enabled"]:
        args = (cfg["hotspot"]["p_max"], cfg["hotspot"]["min_drop"])
        cells = attribution.flag_hotspots(
            attribution.peer_hotspots(this, ["lot_id", "station", "site"]), *args
        )
        stations = attribution.flag_hotspots(
            attribution.peer_hotspots(this, ["lot_id", "station"]), *args
        )
        # 和 chiptest.report 的优先级一致：能定位到 site 就报 site（更具体），否则才报整台测试机。
        # 整机良率低往往只是某个 site 拖下来的，两层都报会把一个问题说成两个。
        for station, g in cells.groupby("station", sort=False):
            worst, sites = g.loc[g["fpy"].idxmin()], sorted(g["site"])
            found.append(
                _anomaly(
                    "chiptest.hotspot",
                    f"{lot}/{station}/site{'+'.join(map(str, sites))}",
                    f"{lot} 测试机 {station} 的 site{'、'.join(map(str, sites))} 良率偏低，"
                    f"最低 FPY {worst['fpy']:.1%}，同 Lot 其余 {worst['rest_fpy']:.1%}"
                    f"（Fisher p={worst['fisher_p']:.1e}）",
                    lot=lot,
                    station=station,
                    sites=sites,
                    fpy=worst["fpy"],
                    rest_fpy=worst["rest_fpy"],
                    fisher_p=worst["fisher_p"],
                )
            )
        for _, r in stations[~stations["station"].isin(cells["station"])].iterrows():
            found.append(
                _anomaly(
                    "chiptest.hotspot",
                    f"{lot}/{r['station']}",
                    f"{lot} 测试机 {r['station']} FPY {r['fpy']:.1%}，同 Lot 其余 {r['rest_fpy']:.1%}"
                    f"（Fisher p={r['fisher_p']:.1e}）",
                    lot=lot,
                    station=r["station"],
                    fpy=r["fpy"],
                    rest_fpy=r["rest_fpy"],
                    fisher_p=r["fisher_p"],
                )
            )

    if cfg["station_parametric"]["enabled"]:
        p = cfg["station_parametric"]
        flags = parametric.flag_station_effects(
            parametric.station_effects(this, cont), p["shift_sigma"], p["std_ratio"], p["p_max"]
        )
        for (station, kind), g in flags.groupby(["station", "kind"]):
            label = (
                "离散度放大（像电源 / 测量噪声）"
                if kind == "noise"
                else "均值偏移（像时序 / 校准偏移）"
            )
            found.append(
                _anomaly(
                    "chiptest.station_parametric",
                    f"{lot}/{station}/{kind}",
                    f"{lot} 测试机 {station} 的 {'、'.join(g['test'])} {label}",
                    lot=lot,
                    station=station,
                    kind=kind,
                    tests=list(g["test"]),
                    max_delta_sigma=g["delta_sigma"].abs().max(),
                    max_std_ratio=g["std_ratio"].max(),
                )
            )

    if cfg["lot_process_shift"]["enabled"] and history["lot_id"].nunique() >= 2:
        p = cfg["lot_process_shift"]
        flags = parametric.flag_lot_effects(
            parametric.lot_effects(history, cont), p["min_sigma"], p["min_tests"]
        )
        g = flags[flags["lot_id"] == lot]
        if len(g):
            found.append(
                _anomaly(
                    "chiptest.lot_process_shift",
                    lot,
                    f"{lot} 在 {len(g)} 个独立测试项上同时偏离此前已测 Lot（{'、'.join(g['test'])}），"
                    "像整批工艺偏移",
                    lot=lot,
                    tests=list(g["test"]),
                    delta_sigma=dict(zip(g["test"], g["delta_sigma"], strict=True)),
                )
            )

    if cfg["wafer_cluster"]["enabled"]:
        scan = wafer.scan_wafers(this, min_size=cfg["wafer_cluster"]["min_size"])
        for _, r in scan[scan["flagged"]].iterrows():
            found.append(
                _anomaly(
                    "chiptest.wafer_cluster",
                    f"{lot}/W{r['wafer_id']}",
                    f"{lot} W{r['wafer_id']} 失败芯片形成 {r['largest_cluster']} 颗的相连集群"
                    f"（随机预期约 {r['expected_cluster']:.1f}，置换检验 p={r['perm_p']:.3f}）",
                    lot=lot,
                    wafer_id=r["wafer_id"],
                    largest_cluster=r["largest_cluster"],
                    expected_cluster=r["expected_cluster"],
                    perm_p=r["perm_p"],
                )
            )
    return found


def evaluate(scope: str, rules: dict, root: Path) -> list[dict]:
    """scope 形如 "aoi:2026-10-14" 或 "chiptest:L04"。"""
    kind, _, value = scope.partition(":")
    if kind == "aoi":
        return check_aoi(value, load_aoi(Paths(root)), rules)
    if kind == "chiptest":
        _, first, tests = load_chip(ChipPaths(root))
        return check_chip(value, first, tests, rules)
    raise ToolError(f"未知巡检范围 {scope}，应为 aoi:YYYY-MM-DD 或 chiptest:Lxx")


# ---------------------------------------------------------------------------
# runs.jsonl：每次巡检追加一行，既是时间线也是去重依据
# ---------------------------------------------------------------------------


def runs_path(root: Path) -> Path:
    return root / "reports" / "patrol" / "runs.jsonl"


def read_runs(root: Path) -> list[dict]:
    path = runs_path(root)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # 写到一半被中断的行不能拖垮其余记录
            continue
    return rows


def _append_run(root: Path, record: dict) -> None:
    path = runs_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# 告警简报与邮件
# ---------------------------------------------------------------------------


def alert_prompt(scope: str, new: list[dict]) -> str:
    """喂给 Agent 的"巡检异常事件"。只给规则判定的事实，不让模型重新判断是否异常。"""
    lines = [f"巡检异常事件：{scope}。规则引擎已判定下列新异常，无需重新判断是否异常："]
    for a in new:
        evidence = {k: v for k, v in a.items() if k not in {"rule", "dedup_key", "summary"}}
        lines.append(
            f"- 规则 {a['rule']}｜{a['summary']}｜证据 {json.dumps(evidence, ensure_ascii=False)}"
        )
    lines.append("请先读取 patrol-alert 模板，再对这些异常下钻出图，按模板写一张告警卡。")
    return "\n".join(lines)


ANOMALY_HEAD = "| 规则 | 对象 | 说明 |"  # 规则级简报里异常表的表头（页面据此识别并去重）


def rule_brief(scope: str, new: list[dict], note: str) -> str:
    """不依赖大模型的规则级简报：保证没有 API Key 或模型出错时，告警也不会丢。"""
    rows = "\n".join(f"| {a['rule']} | `{a['dedup_key']}` | {a['summary']} |" for a in new)
    return (
        f"# 🚨 巡检告警：{scope}\n\n> {note}\n\n"
        f"{ANOMALY_HEAD}\n| --- | --- | --- |\n{rows}\n\n"
        "以上由确定性规则判定，归因需要现场验证。\n"
    )


def _send_email(to: str, subject: str, body: str) -> None:
    """用 config/mailboxes.yaml（或 MAILBOX_CONFIG_PATH）里的 SMTP 邮箱发信。"""
    box = load_mailbox(Path(os.environ.get("MAILBOX_CONFIG_PATH") or MAILBOX_PATH))
    message = EmailMessage()
    message["From"] = formataddr((box.display_name, box.address))
    message["To"], message["Subject"] = to, subject
    message.set_content(body)
    smtp = smtplib.SMTP_SSL if box.use_ssl else smtplib.SMTP
    with smtp(box.host, box.port, timeout=30) as server:
        if box.use_tls and not box.use_ssl:
            server.starttls()
        server.login(box.address, box.passkey)
        server.send_message(message)


def run_scope(
    scope: str,
    *,
    rules: dict | None = None,
    root: Path | None = None,
    force: bool = False,
    use_llm: bool = True,
    agent_factory: Callable[..., tuple[Any, Any]] = create_agent,
    email_to: str = "",
) -> dict:
    """巡检一个范围并追加一行 runs.jsonl，返回这行记录。

    status：ok（没异常）/ suppressed_duplicate（有异常但都已报过）/ alerted（有新异常，已出简报）。
    """
    started = time.perf_counter()
    root = root or Paths.default().root
    rules = rules or load_rules()
    anomalies = evaluate(scope, rules, root)
    seen = {key for run in read_runs(root) for key in run.get("new_keys", [])}
    new = [a for a in anomalies if force or a["dedup_key"] not in seen]

    record: dict[str, Any] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "scope": scope,
        "status": "ok" if not anomalies else "alerted" if new else "suppressed_duplicate",
        "anomalies": anomalies,
        "new_keys": [a["dedup_key"] for a in new],
        "llm_invoked": False,
        "brief_path": None,
        "figures": [],
    }
    if new:  # 只有出现新异常才会走到这里，日常静默时不会创建 Agent
        slug = scope.replace(":", "_")
        text, calls, note = "", [], "规则级简报（未调用大模型）"
        if use_llm:
            try:
                agent, history = agent_factory(output_root=root / "reports" / "patrol" / "figures")
                record["llm_invoked"] = True
                answer: Answer = ask(agent, history, alert_prompt(scope, new), run_id=slug)
                text, calls = answer.text, answer.calls
            except Exception as exc:  # noqa: BLE001 - 模型不可用时降级，告警不能丢
                record["llm_error"] = f"{type(exc).__name__}: {exc}"
                note = f"大模型不可用（{record['llm_error']}），以下为规则级简报"
        brief = root / "reports" / "patrol" / f"{slug}_alert.md"
        brief.parent.mkdir(parents=True, exist_ok=True)
        body = text or rule_brief(scope, new, note)
        brief.write_text(report_markdown(body, calls, root, brief.parent), encoding="utf-8")
        record["brief_path"] = str(brief.relative_to(root))
        record["figures"] = [fig["path"] for call in calls for fig in call["figures"]]
        if email_to:
            try:
                _send_email(email_to, f"[MQE 巡检告警] {scope}", brief.read_text(encoding="utf-8"))
                record["emailed_to"] = email_to
            except Exception as exc:  # noqa: BLE001 - 邮件失败只记录，不影响本地简报
                record["email_error"] = f"{type(exc).__name__}: {exc}"
    record["duration_ms"] = round((time.perf_counter() - started) * 1000)
    _append_run(root, record)
    return record


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def _range(text: str) -> tuple[str, str]:
    start, sep, end = text.partition(":")
    if not (sep and start and end):
        raise argparse.ArgumentTypeError("区间格式应为 起点:终点，例如 2026-10-12:2026-10-15")
    return start, end


def expand_scopes(args: argparse.Namespace, root: Path) -> list[str]:
    if args.as_of:
        return [f"aoi:{pd.Timestamp(args.as_of):%Y-%m-%d}"]
    if args.replay:
        days = pd.date_range(*args.replay)
        return [f"aoi:{d:%Y-%m-%d}" for d in days]
    if args.lot:
        return [f"chiptest:{args.lot.strip().upper()}"]
    start, end = (x.strip().upper() for x in args.replay_lots)
    _, first, _ = load_chip(ChipPaths(root))
    lots = [lot for lot in sorted(first["lot_id"].unique()) if start <= lot <= end]
    if not lots:
        raise ToolError(f"{start}:{end} 内没有 Lot，可用：{sorted(first['lot_id'].unique())}")
    return [f"chiptest:{lot}" for lot in lots]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="主动巡检：规则先行，有新异常才唤醒大模型")
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--as-of", help="按指定日期巡检 AOI（模拟当天收盘定时任务）")
    pick.add_argument("--replay", type=_range, help="连续多日回放 AOI，如 2026-10-12:2026-10-15")
    pick.add_argument("--lot", help="按指定 Lot 巡检芯片测试，如 L04")
    pick.add_argument("--replay-lots", type=_range, help="连续多个 Lot 回放，如 L01:L08")
    parser.add_argument("--force", action="store_true", help="忽略去重，已报过的异常也重新告警")
    parser.add_argument("--no-llm", action="store_true", help="只跑确定性规则，生成规则级简报")
    parser.add_argument(
        "--email-to", default="", help="新告警发邮件到此地址（需配置 mailboxes.yaml）"
    )
    args = parser.parse_args(argv)

    load_env()
    root = Paths.default().root
    try:
        rules = load_rules()
        for scope in expand_scopes(args, root):
            run = run_scope(
                scope,
                rules=rules,
                root=root,
                force=args.force,
                use_llm=not args.no_llm,
                email_to=args.email_to,
            )
            print(
                f"{scope:<22} {run['status']:<20} LLM={'是' if run['llm_invoked'] else '否'}  "
                f"异常 {len(run['anomalies'])}，新 {len(run['new_keys'])}"
                + (f"  → {run['brief_path']}" if run["brief_path"] else "")
            )
            for key in ("llm_error", "email_error"):
                if run.get(key):
                    print(f"  ⚠ {key}: {run[key]}", file=sys.stderr)
    except (ConfigError, ToolError) as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
