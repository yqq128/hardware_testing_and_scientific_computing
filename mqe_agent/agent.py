"""Agno 智能体组装、回答的结构化封装、问答 / 报告命令行入口。

Agno 的核心概念只有四个，本文件把它们各用一处：
  Model   —— OpenAIChat：任意 OpenAI 协议的端点（智谱 / DeepSeek / OpenAI），由 .env 配置
  Toolkit —— tools.py 里的三个工具箱，模型按函数名和 docstring 决定调哪个
  Skills  —— skills/ 下的报告模板；模型先读目录里的说明，需要时才加载某个模板（渐进式披露）
  Agent   —— 把上面三者和 instructions 装在一起，agent.run(提问) 跑完"思考 → 调工具 → 回答"的循环

用法见 README；命令行示例：
  uv run python -m mqe_agent.agent "10-14 号 M03 误报为什么升高？画图说明"
  uv run python -m mqe_agent.agent --report daily --date 2026-10-14
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agno.agent import Agent
from agno.db.in_memory import InMemoryDb
from agno.models.openai import OpenAIChat
from agno.run.base import RunStatus
from agno.skills import LocalSkills, Skills
from dotenv import load_dotenv

from aoi.paths import PROJECT_ROOT, Paths
from mqe_agent.provenance import ConfigError
from mqe_agent.tools import AoiTools, ChipTestTools, History, QpskTools

SKILLS_DIR = PROJECT_ROOT / "skills"  # 报告模板属于代码，不随 AOI_ROOT 切换

# 给模型的行为约束。每条都对应一类线上事故：心算数字、编造口径、把假设说成结论、漏掉溯源。
INSTRUCTIONS = [
    "你是质量工程助手，回答一律使用简体中文。",
    "严禁心算：任何指标、检验结果、排名都必须调用工具获取，不得自己计算或估计。"
    "工具返回 status=error 时，把它给出的生成命令原样告诉用户，不要编造替代结果。",
    "用户要求「日报」「周报」「异常摘要」，或消息以「巡检异常事件」开头时，先调用 "
    "get_skill_instructions('engineering-reporting') 了解场景，再用 "
    "get_skill_reference('engineering-reporting', '<模板文件名>') 读取对应模板，"
    "然后调用工具取真实数据，最后按模板结构填写。",
    "诚实口径：区分「真实产线只复判报警件就能得到的指标」和「依赖模拟真值的指标」，后者必须标注"
    "「仅模拟数据可得」；热点和异常的归因只写「待验证假设 + 现场验证动作」，不下已证实的结论。",
    "回复末尾保留简明的「数据与口径溯源」列表（界面会另外按工具记录渲染完整溯源表）；"
    "图表由界面展示，正文用「见图：标题」指代，不要自己写图片链接。",
]


def load_env() -> None:
    """读取项目根目录的 .env（不覆盖已有的环境变量，所以命令行里临时指定的值优先）。"""
    load_dotenv(PROJECT_ROOT / ".env")


def build_model() -> OpenAIChat:
    """按环境变量构造模型。注意参数名是 id=（不是 model=），base_url 留空则走 OpenAI 官方地址。"""
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise ConfigError(
            "未配置 OPENAI_API_KEY：复制 .env.example 为 .env 并填写。"
            "只想体验确定性巡检，可以用 `python -m mqe_agent.patrol ... --no-llm`。"
        )
    return OpenAIChat(
        id=os.environ.get("OPENAI_MODEL", "glm-4.6"),
        api_key=key,
        base_url=os.environ.get("OPENAI_API_BASE") or None,
        # Agno 默认把 system 消息改名为 developer（OpenAI 新角色名）；智谱、DeepSeek 等
        # 兼容端点不认识它，会直接报错。显式映射回 system，官方 OpenAI 也接受。
        role_map={
            "system": "system",
            "user": "user",
            "assistant": "assistant",
            "tool": "tool",
            "model": "assistant",
        },
    )


def create_agent(
    *, output_root: Path | None = None, model: OpenAIChat | None = None
) -> tuple[Agent, History]:
    """构建挂载三域 8 工具与报告技能的 Agent，并返回三个工具箱共享的调用记录。

    返回的 history 是关键：每次工具调用都会把 ToolEnvelope（图片路径 + 溯源）追加进去，
    界面和报告直接从这里取图与溯源，而不是相信模型转述的文字。
    """
    history = History()
    toolkits = [
        AoiTools(history, output_root),
        ChipTestTools(history, output_root),
        QpskTools(history, output_root),
    ]
    agent = Agent(
        model=model or build_model(),
        tools=toolkits,
        skills=Skills(loaders=[LocalSkills(str(SKILLS_DIR))]),  # 加载时就校验模板格式，写错立即报错
        instructions=INSTRUCTIONS,
        markdown=True,
        db=InMemoryDb(),  # 历史需要存储才能回放；放内存里，进程结束即丢弃，不落盘
        add_history_to_context=True,  # 多轮对话：把最近几轮带给模型，"那 M04 呢"才有上下文
        num_history_runs=3,
        telemetry=False,  # 不向框架方回传使用数据：这里处理的是产线质量数据
    )
    return agent, history


@dataclass
class Answer:
    """一次提问的完整结果：模型文字 + 本轮所有工具信封（图片与溯源从这里取）。"""

    text: str
    reasoning: str
    calls: list[dict]
    run_id: str

    @property
    def figures(self) -> list[dict]:
        return [fig for call in self.calls for fig in call["figures"]]


def _plain(text: Any, limit: int = 240) -> str:
    """错误原文可能是整页 HTML（网关报错）：去掉标签、压缩空白、截断，界面上才读得懂。"""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(text))).strip()[:limit]


def ask(agent: Agent, history: History, prompt: str, run_id: str | None = None) -> Answer:
    """清空上一轮记录 → 让 Agent 跑完 → 取出文字、思考过程和本轮工具记录。"""
    history.begin(run_id)
    result = agent.run(prompt)
    # 注意：Agno 遇到鉴权失败、额度用完、端点不可达时不抛异常，而是返回 status=error 的结果，
    # content 里是错误原文。不拦住的话，错误页会被当成"回答"展示，巡检也不会触发降级。
    if getattr(result, "status", None) == RunStatus.error:
        raise RuntimeError(f"模型调用失败：{_plain(result.content)}")
    # reasoning_content 是 Agno 对"带思考过程的模型"的原生支持，不需要也不要设 reasoning=True。
    return Answer(
        text=str(result.content or ""),
        reasoning=str(result.reasoning_content or ""),
        calls=list(history),
        run_id=history.run_id,
    )


# ---------------------------------------------------------------------------
# 溯源展示：界面和落盘报告共用，所有空值都转成 "-"，页面上不会出现 None
# ---------------------------------------------------------------------------


def _fmt(value: Any) -> str:
    if value is None or value == "" or value == []:
        return "-"
    if isinstance(value, list):
        return "、".join(_fmt(v) for v in value)
    if isinstance(value, dict):
        return "，".join(f"{k}={_fmt(v)}" for k, v in value.items())
    return str(value)


def provenance_rows(calls: list[dict]) -> list[dict[str, str]]:
    """每次工具调用一行：数据文件、行数、范围、口径、边界提示。失败的调用也留一行。"""
    rows = []
    for call in calls:
        if call["status"] != "ok":
            rows.append(
                {
                    "工具": call["tool"],
                    "数据文件": "-",
                    "行数（用/总）": "-",
                    "范围": "-",
                    "统计口径": "-",
                    "边界提示": f"调用失败：{call['summary']}",
                }
            )
            continue
        prov = call["provenance"]
        sources = prov["sources"]
        rows.append(
            {
                "工具": call["tool"],
                "数据文件": "；".join(f"{s['path']}（{s['modified']}）" for s in sources),
                "行数（用/总）": "；".join(
                    f"{s['rows_used']:,} / {s['rows_total']:,}" for s in sources
                ),
                "范围": _fmt(prov["scope"]),
                "统计口径": "；".join(prov["metric_definitions"]) or "-",
                "边界提示": "；".join(prov["caveats"]) or "-",
            }
        )
    return rows


def report_markdown(text: str, calls: list[dict], root: Path, md_dir: Path) -> str:
    """把模型正文 + 图表 + 代码生成的溯源拼成一份可独立阅读的 Markdown。"""
    parts = [text.strip(), ""]
    figures = [fig for call in calls for fig in call["figures"]]
    if figures:
        parts.append("## 图表\n")
        for fig in figures:
            link = os.path.relpath(root / fig["path"], md_dir)
            parts.append(f"![{fig['title']}]({link})\n")
    if calls:  # 规则级简报没有调用过任何工具：不写一个空的溯源标题
        parts.append("## 数据与口径溯源（代码生成）\n")
        for row in provenance_rows(calls):
            parts.append(f"- **{row['工具']}**")
            parts += [f"  - {key}：{value}" for key, value in row.items() if key != "工具"]
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# 一键报告与命令行
# ---------------------------------------------------------------------------


def report_prompt(kind: str, *, date="", start="", end="", target="") -> str:
    """把"生成某种报告"翻译成给模型的自然语言指令；缺参数就抛 ValueError，不让模型猜日期。"""
    if kind == "daily":
        if not date:
            raise ValueError("--report daily 需要 --date YYYY-MM-DD")
        return f"请生成 {date} 的 AOI 日报，先读取 daily-report 模板。"
    if kind == "weekly":
        if not (start and end):
            raise ValueError("--report weekly 需要 --start 和 --end（YYYY-MM-DD）")
        extra = f"，并另外汇总：{target}" if target else ""
        return f"请生成 {start} 至 {end} 的质量周报{extra}，先读取 weekly-report 模板。"
    if kind == "anomaly":
        if not target:
            raise ValueError('--report anomaly 需要 --target，例如 --target "chiptest L04 T02"')
        return f"请针对「{target}」生成专项异常排查卡，先读取 anomaly-brief 模板。"
    raise ValueError(f"未知报告类型 {kind}")


def _print_answer(answer: Answer) -> None:
    print(answer.text)
    if answer.figures:
        print("\n图表：")
        for fig in answer.figures:
            print(f"  - {fig['title']}：{fig['path']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="质量工程智能助手：自然语言分析与报告草稿")
    parser.add_argument(
        "question", nargs="*", help="自然语言问题；留空且不带 --report 则进入多轮对话"
    )
    parser.add_argument(
        "--report", choices=["daily", "weekly", "anomaly"], help="一键生成并落盘报告"
    )
    parser.add_argument("--date", default="", help="daily：日期 YYYY-MM-DD")
    parser.add_argument("--start", default="", help="weekly：起始日期")
    parser.add_argument("--end", default="", help="weekly：结束日期")
    parser.add_argument("--target", default="", help='anomaly：对象，如 "chiptest L04 T02"')
    args = parser.parse_args(argv)

    prompt = None
    if args.report:
        try:
            prompt = report_prompt(
                args.report, date=args.date, start=args.start, end=args.end, target=args.target
            )
        except ValueError as exc:
            parser.error(str(exc))
    elif args.question:
        prompt = " ".join(args.question)

    load_env()
    try:
        agent, history = create_agent()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    root = Paths.default().root
    try:
        if prompt:
            answer = ask(agent, history, prompt)
            _print_answer(answer)
            if args.report:
                md_dir = root / "reports" / "agent" / answer.run_id
                md_dir.mkdir(parents=True, exist_ok=True)
                path = md_dir / f"{args.report}_report.md"
                path.write_text(
                    report_markdown(answer.text, answer.calls, root, md_dir), encoding="utf-8"
                )
                print(f"\n报告已保存：{path.relative_to(root)}")
            return 0
        print("多轮对话模式，输入 exit 或空行退出。")  # REPL：同一个 agent 复用，保留对话上下文
        while (line := input("你> ").strip()) and line.lower() not in {"exit", "quit"}:
            _print_answer(ask(agent, history, line))
    except (EOFError, KeyboardInterrupt):
        print()
    except Exception as exc:  # noqa: BLE001 - 网络 / 鉴权 / 额度错误：给出原因，不打印整段堆栈
        print(f"调用大模型失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
