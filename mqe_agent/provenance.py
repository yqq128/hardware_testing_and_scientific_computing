"""工具返回信封（ToolEnvelope）、代码层溯源构造与 YAML 配置读取。

防幻觉的关键在这里：溯源信息（表名、行数、时间/Lot 范围、统计口径）由 Python 代码直接组装，
不靠 Prompt 让大模型凭记忆手写；界面再从工具执行记录里原样渲染，模型漏写也不影响。
"""

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


class ConfigError(Exception):
    """配置缺失或写错：启动时快速失败，不静默带病运行。"""


def jsonable(obj: Any) -> Any:
    """把 numpy / pandas 对象转成能 json.dumps 的结构；NaN、inf、NaT 统一变成 None。"""
    if obj is None or obj is pd.NaT or obj is pd.NA:
        return None
    if isinstance(obj, pd.DataFrame):
        return jsonable(obj.to_dict("records"))
    if isinstance(obj, pd.Series):
        return jsonable(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, np.ndarray)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, datetime):  # pd.Timestamp 也是 datetime 的子类
        ts = pd.Timestamp(obj)
        return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.isoformat()
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if math.isnan(obj) or math.isinf(obj) else float(obj)
    return obj if isinstance(obj, str) else str(obj)


def rel_path(path: Path, root: Path) -> str:
    """工程根目录内的文件写相对路径（页面和报告里更好读），根目录外的保留绝对路径。"""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def file_source(path: Path, root: Path, rows_total: int, rows_used: int | None = None) -> dict:
    """一条数据来源：文件相对路径、总行数、本次过滤后行数、文件修改时间。"""
    mtime = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
    return {
        "path": rel_path(path, root),
        "rows_total": rows_total,
        "rows_used": rows_total if rows_used is None else rows_used,
        "modified": mtime,
    }


def make_provenance(
    domain: str, sources: list[dict], scope: dict, metric_definitions: list[str], caveats: list[str]
) -> dict:
    """五个字段对 AOI / ChipTest / QPSK 三个域通用，字段内容的语义各域不同（见 RFC §4.2）。"""
    return {
        "domain": domain,
        "sources": sources,
        "scope": jsonable(scope),
        "metric_definitions": metric_definitions,
        "caveats": caveats,
    }


@dataclass(frozen=True)
class ToolEnvelope:
    """每个工具统一返回的结构；frozen 保证构造后不会被后续代码改动。"""

    status: str  # "ok" | "error"
    tool: str
    summary: str  # 一句话确定性结果摘要
    data: dict[str, Any] = field(default_factory=dict)  # NaN 已转 None
    figures: list[dict[str, str]] = field(default_factory=list)  # [{"title", "path"}]
    provenance: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def ok(cls, tool, summary, data, figures, provenance) -> "ToolEnvelope":
        return cls("ok", tool, summary, jsonable(data), figures, provenance)

    @classmethod
    def error(cls, tool: str, message: str) -> "ToolEnvelope":
        """错误信息里要带上可执行的恢复命令，模型会原样转述给用户。"""
        return cls("error", tool, message)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


# ---------------------------------------------------------------------------
# YAML 配置：与 email-agent 的 mailbox_config.py 同一套防坑设计
# ---------------------------------------------------------------------------

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    """递归展开 ${VAR}：环境变量未设置或为空就报错，密钥缺失不能静默变成空串。"""
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, str):
        missing = [m for m in _ENV_REF.findall(value) if not os.environ.get(m)]
        if missing:
            raise ConfigError(
                f"配置引用的环境变量未设置或为空: {', '.join(missing)}（请写入 .env）"
            )
        return _ENV_REF.sub(lambda m: os.environ[m.group(1)], value)
    return value


def load_yaml(path: Path) -> dict:
    """读取 YAML 并展开 ${ENV_VAR}；文件不存在、解析失败、顶层不是字典都抛 ConfigError。"""
    if not path.is_file():
        raise ConfigError(f"配置文件不存在: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name} 不是合法 YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name} 顶层应是字典")
    return _expand_env(raw)


@dataclass(frozen=True)
class Mailbox:
    """发件邮箱（只发告警，不收信，所以只有 SMTP）。"""

    name: str
    address: str
    display_name: str
    host: str
    port: int
    use_ssl: bool
    use_tls: bool
    passkey: str


def load_mailbox(path: Path) -> Mailbox:
    """取 default 邮箱（没有就取第一个）；名称类字段统一 str()，防止 163 之类的纯数字被 YAML 读成 int。"""
    items = load_yaml(path).get("mailboxes")
    if not items or not isinstance(items, list):
        raise ConfigError(f"{path.name} 缺少 mailboxes 列表")
    raw = next((m for m in items if m.get("default")), items[0])
    smtp = raw.get("smtp") or {}
    try:
        box = Mailbox(
            name=str(raw["name"]),
            address=str(raw["address"]),
            display_name=str(raw.get("display_name") or raw["name"]),
            host=str(smtp["host"]),
            port=int(smtp["port"]),
            use_ssl=bool(smtp.get("use_ssl", False)),
            use_tls=bool(smtp.get("use_tls", False)),
            passkey=str(smtp.get("passkey") or ""),
        )
    except KeyError as exc:
        raise ConfigError(f"{path.name} 的邮箱配置缺少字段 {exc}") from exc
    if not box.passkey:
        raise ConfigError(f"邮箱 {box.name} 的 smtp.passkey 为空")
    return box
