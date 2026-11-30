# 智能助手与主动巡检：Tab1 用自然语言做分析、生成报告；Tab2 回放"日常静默 → 异常主动报警"。
# 和前几页一样是"读数据 → 画页面"的直线脚本：每次点击或输入，Streamlit 都会从头重跑整个脚本，
# 所以凡是"要跨次重跑保留"的东西（智能体、聊天记录），都要放进缓存或 st.session_state。

import os
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from aoi.paths import Paths
from chiptest.paths import ChipPaths
from mqe_agent import patrol
from mqe_agent.agent import Answer, ask, create_agent, load_env, provenance_rows
from mqe_agent.provenance import ConfigError
from mqe_agent.tools import ToolError, load_aoi, load_chip

st.set_page_config(page_title="智能助手与巡检", layout="wide")
st.title("智能助手与主动巡检")
st.caption(
    "数据均为模拟数据。所有数字都由确定性工具计算，大模型只负责选工具和起草文字；"
    "图表与「数据与口径溯源」由代码按工具调用记录生成，不依赖模型转述。"
)

load_env()  # 读 .env 里的模型配置；没有 .env 时页面照常打开，只是问答和 LLM 巡检不可用
ROOT = Paths.default().root
HAS_KEY = bool(os.environ.get("OPENAI_API_KEY", "").strip())

STATUS_LABEL = {"ok": "正常", "alerted": "已告警", "suppressed_duplicate": "重复抑制（已报过）"}
QUICK_PROMPTS = {
    "生成 10-14 AOI 日报": "请生成 2026-10-14 的 AOI 日报，先读取 daily-report 模板。",
    "生成 AOI 周报 (10-12~10-18)": "请生成 2026-10-12 至 2026-10-18 的 AOI 质量周报，先读取 weekly-report 模板。",
    "生成 ChipTest L04 异常摘要": "请针对「chiptest L04」生成专项异常排查卡，先读取 anomaly-brief 模板。",
}


@st.cache_resource
def get_agent():
    """智能体（含工具箱和调用记录）整个服务进程只建一次。

    cache_resource 和 cache_data 的区别：cache_data 每次返回副本（要序列化，适合 DataFrame），
    cache_resource 原样返回同一个对象（适合连接、模型这类不可复制的单例）。
    放在函数里而不是页面顶部，是为了没有 API Key 时页面仍能打开；建不出来的异常不会被缓存，
    配好 .env 后再点一次就行。
    注意它是进程级共享的：本页面按"本机单人使用"设计，多人同时问答会共用一份对话记忆。
    """
    return create_agent()


def show_figures(figures: list[dict]) -> None:
    # 用 st.image 展示 Matplotlib 出的 PNG，而不是 st.bar_chart：多系列时后者会把柱子堆叠失真。
    # 每行两张；最后一行只有一张时，zip 在较短的一侧结束，不需要补空位。
    for start in range(0, len(figures), 2):
        for col, fig in zip(st.columns(2), figures[start : start + 2], strict=False):
            col.image(str(ROOT / fig["path"]), caption=fig["title"], width="stretch")


def brief_for_display(text: str) -> str:
    """简报里的图片链接是相对路径，st.markdown 解析不了（改用 st.image 展示），要去掉；
    规则级简报自带的异常表与上方 st.table 重复，也去掉。其余内容（含代码生成的溯源表）原样保留。"""
    kept, in_anomaly_table = [], False
    for line in text.splitlines():
        in_anomaly_table = (in_anomaly_table or line.startswith(patrol.ANOMALY_HEAD)) and (
            line.startswith("|")
        )
        if not in_anomaly_table and not line.startswith("!["):
            kept.append(line)
    return "\n".join(kept)


def show_provenance(calls: list[dict]) -> None:
    if not calls:
        return
    with st.expander("数据与口径溯源（代码硬生成）", expanded=True):
        # provenance_rows 已把所有空值换成 "-"：st.dataframe 的前端会把空值显示成 None。
        # 这里用 st.table 而不是 st.dataframe，因为口径和提示是长句，表格需要自动换行。
        st.table(pd.DataFrame(provenance_rows(calls)).set_index("工具"))


def show_assistant(message: dict) -> None:
    if message["reasoning"]:
        with st.expander("思考过程"):
            st.markdown(message["reasoning"])
    st.markdown(message["content"])
    show_figures([fig for call in message["calls"] for fig in call["figures"]])
    show_provenance(message["calls"])


tab_chat, tab_patrol = st.tabs(["💬 智能问答与报告", "🚨 自动巡检回放"])

# ---------------------------------------------------------------------------
# Tab 1：对话与报告
# ---------------------------------------------------------------------------
with tab_chat:
    # session_state 是"每个浏览器会话一份"的字典，脚本重跑时不会丢：用来存聊天记录、图片路径和溯源。
    messages: list[dict] = st.session_state.setdefault("messages", [])

    st.write("快捷指令：")
    quick = st.columns(len(QUICK_PROMPTS))
    for col, (label, text) in zip(quick, QUICK_PROMPTS.items(), strict=True):
        if col.button(label, width="stretch", disabled=not HAS_KEY):
            st.session_state["pending"] = text
    if not HAS_KEY:
        st.warning(
            "未检测到 OPENAI_API_KEY：问答与报告生成需要大模型。复制 `.env.example` 为 `.env` "
            "并填写后刷新页面。右侧「自动巡检回放」不需要 Key 也能体验。"
        )

    for message in messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant":
                show_assistant(message)
            else:
                st.markdown(message["content"])

    # 快捷按钮点击时问题存进 session_state，下一轮重跑时取出来，和手输的问题走同一条路。
    prompt = st.chat_input("例如：10-14 号 M03 误报为什么升高？画图说明", disabled=not HAS_KEY)
    prompt = prompt or st.session_state.pop("pending", None)
    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("分析中：选择工具、计算、出图……"):
                    agent, history = get_agent()
                    answer: Answer = ask(agent, history, prompt)
            except ConfigError as exc:
                st.error(str(exc))
            except Exception as exc:  # noqa: BLE001 - 网络 / 鉴权 / 额度问题：给出原因即可
                st.error(f"调用大模型失败：{type(exc).__name__}: {exc}")
            else:
                reply = {
                    "role": "assistant",
                    "content": answer.text,
                    "reasoning": answer.reasoning,
                    "calls": answer.calls,
                }
                show_assistant(reply)
                messages += [{"role": "user", "content": prompt}, reply]

    if messages and st.button("清空对话"):
        st.session_state["messages"] = []
        get_agent.clear()  # 同时丢掉智能体的多轮记忆，下一个问题重新开始
        st.rerun()

# ---------------------------------------------------------------------------
# Tab 2：巡检回放
# ---------------------------------------------------------------------------
with tab_patrol:
    st.markdown(
        "**规则先行，有新异常才叫醒大模型。** 先用确定性规则（阈值见 `config/patrol_rules.yaml`）扫描，"
        "没有异常只记一行心跳；出现新异常才让智能体下钻出图、写告警卡。回放时只使用所选日期（或 Lot）"
        "及之前的数据，不偷看未来。"
    )
    kind = st.radio("巡检对象", ["AOI（按日期）", "ChipTest（按 Lot）"], horizontal=True)
    scope = None
    try:
        if kind.startswith("AOI"):
            dates = load_aoi(Paths(ROOT))["date"]
            day = st.date_input(
                "巡检日期（as-of）",
                value=date(2026, 10, 14),
                min_value=dates.min().date(),
                max_value=dates.max().date(),
            )
            scope = f"aoi:{day:%Y-%m-%d}"
        else:
            _, first, _ = load_chip(ChipPaths(ROOT))
            lot = st.selectbox("Lot", sorted(first["lot_id"].unique()), index=3)
            scope = f"chiptest:{lot}"
    except ToolError as exc:  # 数据没生成：告诉用户命令，不让页面报堆栈
        st.error(str(exc))

    options = st.columns(2)
    no_llm = options[0].checkbox(
        "仅跑确定性规则（不调大模型）",
        value=not HAS_KEY,
        disabled=not HAS_KEY,
        help="没有 API Key 时只能用这种方式；告警简报是规则级的，没有智能体的下钻图。",
    )
    force = options[1].checkbox("忽略去重（--force）", help="已经报过的异常也重新告警。")

    if st.button("立即执行巡检", type="primary", disabled=scope is None):
        try:
            with st.spinner("巡检中……"):
                run = patrol.run_scope(scope, use_llm=not no_llm, force=force)
        except (ConfigError, ToolError) as exc:
            st.error(str(exc))
        else:
            summary = f"{scope}：{STATUS_LABEL[run['status']]}，调用大模型：{'是' if run['llm_invoked'] else '否'}"
            {"ok": st.success, "alerted": st.warning, "suppressed_duplicate": st.info}[
                run["status"]
            ](summary)
            if run.get("llm_error"):
                st.info(f"大模型未能生成简报，已降级为规则级简报：{run['llm_error']}")

    st.subheader("巡检时间线")
    runs = patrol.read_runs(ROOT)
    if not runs:
        st.info(
            "还没有巡检记录（`reports/patrol/runs.jsonl` 不存在）。点击上面的按钮，或在终端运行 "
            "`uv run python -m mqe_agent.patrol --replay 2026-10-12:2026-10-15 --no-llm`。"
        )
    else:
        timeline = pd.DataFrame(
            {
                "时间": [r["timestamp"] for r in runs],
                "范围": [r["scope"] for r in runs],
                "状态": [STATUS_LABEL.get(r["status"], r["status"]) for r in runs],
                "LLM 调用": ["是" if r["llm_invoked"] else "否" for r in runs],
                "异常数": [len(r["anomalies"]) for r in runs],
                "新告警": [len(r["new_keys"]) for r in runs],
                "耗时 ms": [r.get("duration_ms") or "-" for r in runs],
                "简报": [r["brief_path"] or "-" for r in runs],
            }
        )
        st.dataframe(timeline.iloc[::-1], hide_index=True, width="stretch")

        alerts = [
            r for r in reversed(runs) if r["brief_path"] and (ROOT / r["brief_path"]).exists()
        ]
        st.subheader("最新告警")
        if not alerts:
            st.caption("目前所有巡检都正常，没有告警简报。")
        for i, run in enumerate(alerts[:5]):
            with st.expander(f"{run['scope']} · {run['timestamp']}", expanded=i == 0):
                found = pd.DataFrame(run["anomalies"])[["rule", "dedup_key", "summary"]]
                st.table(
                    found.rename(
                        columns={"rule": "规则", "dedup_key": "对象", "summary": "说明"}
                    ).set_index("规则")
                )
                st.markdown(
                    brief_for_display((ROOT / run["brief_path"]).read_text(encoding="utf-8"))
                )
                show_figures([{"title": Path(f).stem, "path": f} for f in run["figures"]])
