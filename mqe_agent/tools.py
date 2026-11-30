"""3 个 Agno Toolkit、8 个"分析意图级"工具（AOI 3 + ChipTest 3 + QPSK 2）。

分工（ADR-02/03）：工具只做 参数校验 → 调用仓库里已有、有 pytest 覆盖的 aoi / chiptest / qpsk 函数 →
打包 ToolEnvelope。这里不写任何统计公式，指标和图表 100% 来自现有模块；LLM 只负责选工具和起草文字。

写法约定：被 @_tool 装饰的方法返回 ToolEnvelope，装饰器负责 ① 把 ToolError 和未预期异常变成
status="error" 的信封（不让一次失败打断整轮对话）② 追加到 self.history ③ 序列化成 JSON 字符串交给模型。
"""

import functools
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from agno.tools import Toolkit
from matplotlib.figure import Figure
from scipy import stats

from aoi import data as aoi_data
from aoi import diagnosis, review_model
from aoi import plots as aoi_plots
from aoi.metrics import overall_summary, rollup
from aoi.paths import Paths
from chiptest import attribution, efficiency, evaluation, parametric, wafer, yield_analysis
from chiptest import data as chip_data
from chiptest import plots as chip_plots
from chiptest.paths import ChipPaths
from chiptest.report import PAT_PREDICTORS, PAT_STATIC_TESTS, PAT_TARGET
from mqe_agent.provenance import ToolEnvelope, file_source, make_provenance, rel_path
from qpsk import pipeline as qpsk

# 工具常在后台线程或无显示环境里画图，必须用不依赖 GUI 的后端。
matplotlib.use("Agg")


class ToolError(Exception):
    """可预期的失败（缺文件、空筛选、参数不合法）；消息里要带上可执行的恢复命令。"""


class History(list):
    """本轮所有工具调用的信封记录（就是 list[dict]），同时记着本轮 run_id。

    图片落在 output_root/<run_id>/；run_id 为空串时图片直接平铺在 output_root。
    """

    def __init__(self, run_id: str | None = None):
        super().__init__()
        self.run_id = ""
        self.begin(run_id)

    def begin(self, run_id: str | None = None) -> None:
        """开始新一轮：清空记录，换新的 run_id（巡检传入范围名，如 aoi_2026-10-14）。"""
        self.clear()
        self.run_id = (
            time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4] if run_id is None else run_id
        )


_CACHE: dict[str, tuple[float, Any]] = {}


def _cached(key: str, path: Path, build: Callable[[], Any]) -> Any:
    """按 (key, 文件 mtime) 懒加载：同一份数据不重复读盘或重算，流水线刷新文件后自动失效。

    缓存里的对象被所有工具共享，只能读、不能改（切片和 assign 都会得到新对象，没问题）。
    """
    mtime = path.stat().st_mtime
    key = f"{key}|{path.resolve()}"  # 按真实路径区分：指向同一份数据的软链接共享缓存
    hit = _CACHE.get(key)
    if hit is None or hit[0] != mtime:
        hit = _CACHE[key] = (mtime, build())
    return hit[1]


def _require(path: Path, root: Path, command: str) -> Path:
    if not path.exists():
        raise ToolError(f"找不到 {rel_path(path, root)}。请先运行 `{command}`。")
    return path


def _tool(fn: Callable[..., ToolEnvelope]) -> Callable[..., str]:
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs) -> str:
        try:
            envelope = fn(self, *args, **kwargs)
        except ToolError as exc:
            envelope = ToolEnvelope.error(fn.__name__, str(exc))
        except Exception as exc:  # noqa: BLE001 - 兜底：异常变成模型可读的错误信息
            envelope = ToolEnvelope.error(fn.__name__, f"{type(exc).__name__}: {exc}")
        self.history.append(envelope.to_dict())
        return envelope.to_json()

    return wrapper


def _ids(values: list[str] | None) -> list[str]:
    return [v.strip().upper() for v in values or [] if v.strip()]


class _ToolsBase(Toolkit):
    """三个 Toolkit 共用：共享 history、图片落盘。状态都在实例属性上，没有模块级全局变量。"""

    def __init__(self, name, tools, history: History | None, output_root: Path | None):
        self.root = Paths.default().root  # 测试里用环境变量 AOI_ROOT 指向临时目录
        self.paths, self.chip_paths = Paths(self.root), ChipPaths(self.root)
        self.history = history if history is not None else History()
        self.output_root = Path(output_root) if output_root else self.root / "reports" / "agent"
        super().__init__(name=name, tools=tools)

    def _fig_path(self, name: str) -> Path:
        """本轮内文件名唯一：同一个工具在一轮里被调用两次也不会互相覆盖。"""
        taken = {Path(f["path"]).name for call in self.history for f in call["figures"]}
        stem, suffix, candidate, n = Path(name).stem, Path(name).suffix, name, 2
        while candidate in taken:
            candidate, n = f"{stem}_{n}{suffix}", n + 1
        directory = self.output_root / self.history.run_id
        directory.mkdir(parents=True, exist_ok=True)
        return directory / candidate

    def _plots(self, include_plot: bool, specs: list[tuple[str, str, Callable[[], Figure]]]):
        """specs = [(标题, 文件名, 画图函数)]；画图函数是 lambda，include_plot=False 时一张都不画。"""
        if not include_plot:
            return []
        aoi_plots.use_style()
        figures = []
        for title, name, build in specs:
            path = self._fig_path(name)
            aoi_plots.save_figure(build(), path.parent, path.name)
            figures.append({"title": title, "path": rel_path(path, self.root)})
        return figures


# ---------------------------------------------------------------------------
# AOI
# ---------------------------------------------------------------------------


def _date_bound(text: str, name: str) -> pd.Timestamp | None:
    if not text:
        return None
    try:
        return pd.Timestamp(text).normalize()
    except (ValueError, TypeError) as exc:
        raise ToolError(f"{name}='{text}' 不是有效日期，请用 YYYY-MM-DD") from exc


def _filter_aoi(clean, start_date, end_date, line_ids=None, machine_ids=None, shifts=None):
    view = clean
    if (lo := _date_bound(start_date, "start_date")) is not None:
        view = view[view["date"] >= lo]
    if (hi := _date_bound(end_date, "end_date")) is not None:
        view = view[view["date"] <= hi]
    for column, values in (("line_id", line_ids), ("machine_id", machine_ids), ("shift", shifts)):
        if values:
            view = view[view[column].isin(values)]
    if view.empty:
        raise ToolError(
            f"筛选后没有数据（数据日期范围 {clean['date'].min():%Y-%m-%d} ~ "
            f"{clean['date'].max():%Y-%m-%d}）。请放宽日期、产线、设备或班次条件。"
        )
    return view


def _aoi_provenance(paths, clean, used, scope, *, first_pass_only=True, definitions=(), caveats=()):
    scope = {"start_date": used["date"].min(), "end_date": used["date"].max()} | scope
    defs = [
        "统计单位：每件产品首检 (is_first_pass=True)，指标再限定有参考判定 (has_reference)"
        if first_pass_only
        else "统计单位：全部检测记录（含复测）",
        "良品误报率 FPR = FP / (FP + TN)；报警中误报占比 = FP / 报警数 = 1 - Precision",
        *definitions,
    ]
    notes = [
        "数据为模拟数据，每条记录都有参考判定；真实产线通常只复判报警件，"
        "FPR / Recall 依赖放行件的参考判定，仅模拟数据可得",
        *caveats,
    ]
    if not first_pass_only:
        notes.insert(
            0,
            "first_pass_only=False：同一产品的复测记录被重复计数，报警数和误报数被放大，"
            "不能与首检口径的数字直接比较",
        )
    sources = [file_source(paths.clean, paths.root, len(clean), len(used))]
    return make_provenance("aoi", sources, scope, defs, notes)


def _rethreshold(base: review_model.ExperimentResult, target_recall: float):
    """换一个 Recall 目标：阈值只在验证集上选，测试集只拿来评估一次（严禁拿测试集调参）。"""
    threshold = review_model.choose_threshold(base.valid_sweep, target_recall)
    if threshold == base.chosen_threshold:
        return base
    row = base.test_sweep[base.test_sweep["threshold"] == threshold].iloc[0]
    ci = stats.binomtest(int(row["defects_caught"]), base.defects_total).proportion_ci(
        confidence_level=0.95, method="exact"
    )
    test_eval = base.test_eval.assign(released=base.test_proba < threshold)
    first = test_eval[test_eval["is_first_pass"]]
    return replace(
        base,
        chosen_threshold=threshold,
        test_row=row,
        recall_ci=(float(ci.low), float(ci.high)),
        fp_released=int(row["false_positives_released"]),
        test_eval=test_eval,
        drift=review_model.drift_table(test_eval),
        end_to_end=replace(
            base.end_to_end,
            model_missed_first=int(first[first["y"] == 1]["released"].sum()),
        ),
    )


def load_aoi(paths: Paths) -> pd.DataFrame:
    """清洗后的 AOI 明细，按文件 mtime 缓存；工具和巡检共用。"""
    path = _require(paths.clean, paths.root, "uv run python -m aoi.pipeline")
    return _cached(f"aoi:{path}", path, lambda: aoi_data.load_clean(path))


class AoiTools(_ToolsBase):
    def __init__(self, history: History | None = None, output_root: Path | None = None):
        tools = [
            self.query_aoi_overview,
            self.diagnose_aoi_anomalies,
            self.inspect_aoi_review_model,
        ]
        super().__init__("aoi_tools", tools, history, output_root)

    def _clean(self) -> pd.DataFrame:
        return load_aoi(self.paths)

    @_tool
    def query_aoi_overview(
        self,
        start_date: str = "",
        end_date: str = "",
        line_ids: list[str] | None = None,
        machine_ids: list[str] | None = None,
        shifts: list[str] | None = None,
        first_pass_only: bool = True,
        include_plot: bool = True,
    ) -> ToolEnvelope:
        """AOI 概览：指定日期/产线/设备/班次内的检测量、报警趋势、各机台误报率（日报、周报的核心入口）。

        Args:
            start_date: 起始日期 YYYY-MM-DD，留空表示不限。
            end_date: 结束日期 YYYY-MM-DD（含当天），留空表示不限。
            line_ids: 产线列表，如 ["L01"]，留空表示全部。
            machine_ids: 设备列表，如 ["M03"]，留空表示全部。
            shifts: 班次列表，取值 day / swing / night，留空表示全部。
            first_pass_only: 只统计每件产品的首检（默认且推荐）；设为 False 会把复测重复计数。
            include_plot: 是否生成图表。
        """
        clean = self._clean()
        view = _filter_aoi(clean, start_date, end_date, line_ids, machine_ids, shifts)
        if first_pass_only:
            view = aoi_data.first_pass(view)
        reviewed = view[view["is_alarm"] & view["has_reference"]]
        verified = aoi_data.with_reference(view)
        data: dict[str, Any] = {
            "inspections": len(view),
            "alarms": int(view["is_alarm"].sum()),
            "reviewed_alarms": len(reviewed),
            "fp_share_of_reviewed_alarms": reviewed["is_false_positive"].mean()
            if len(reviewed)
            else None,
        }
        if len(verified):
            by_day = rollup(verified, "date")
            data["simulated_truth_metrics"] = overall_summary(verified)
            data["by_day"] = by_day[["date", "inspections", "alarms", "fp", "fpr"]]
            data["by_machine"] = rollup(verified, "machine_id")
        figures = self._plots(
            include_plot and len(verified) > 0,
            [
                (
                    "每日误报量与良品误报率",
                    "aoi_daily_false_positives.png",
                    lambda: aoi_plots.daily_false_positives(verified),
                ),
                (
                    "各机台良品误报率",
                    "aoi_fpr_by_machine.png",
                    lambda: aoi_plots.fpr_by_machine(verified),
                ),
            ],
        )
        scope = {
            "lines": line_ids or "all",
            "machines": machine_ids or "all",
            "shifts": shifts or "all",
        }
        summary = (
            f"{view['date'].min():%Y-%m-%d} ~ {view['date'].max():%Y-%m-%d}："
            f"检测 {data['inspections']:,}，报警 {data['alarms']:,}，"
            f"已复判报警中误报占比 {pct(data['fp_share_of_reviewed_alarms'])}"
            + (
                f"，良品误报率 {data['simulated_truth_metrics']['fpr']:.2%}（仅模拟数据可得）"
                if len(verified)
                else ""
            )
        )
        provenance = _aoi_provenance(
            self.paths, clean, view, scope, first_pass_only=first_pass_only
        )
        return ToolEnvelope.ok("query_aoi_overview", summary, data, figures, provenance)

    @_tool
    def diagnose_aoi_anomalies(
        self,
        start_date: str = "",
        end_date: str = "",
        machine_id: str = "",
        day: str = "",
        z_threshold: float = 4.0,
        include_plot: bool = True,
    ) -> ToolEnvelope:
        """AOI 误报突增排查：设备×日期热力图、单机单日三维对照（Fisher 检验 + 亮度衰减）、跨机台反光批次筛查、夜班检验。

        不指定 machine_id 和 day 时，自动定位全局误报率最高的（设备, 日期）并下钻。

        Args:
            start_date: 分析窗口起始日期 YYYY-MM-DD，留空表示不限。
            end_date: 分析窗口结束日期 YYYY-MM-DD，留空表示不限。
            machine_id: 要下钻的设备，如 "M03"；留空则在所有设备里找峰值。
            day: 要下钻的日期 YYYY-MM-DD；留空则在所有日期里找峰值。
            z_threshold: 批次误报率 Z 分数的异常阈值，默认 4.0。
            include_plot: 是否生成图表。
        """
        clean = self._clean()
        view = _filter_aoi(clean, start_date, end_date)
        verified = aoi_data.with_reference(aoi_data.first_pass(view))
        machine_day = diagnosis.machine_day_table(verified)
        cells = machine_day
        if machine_id:
            cells = cells[cells["machine_id"] == machine_id.strip().upper()]
        if day:
            cells = cells[cells["date"] == _date_bound(day, "day")]
        if cells["fpr"].notna().sum() == 0:
            raise ToolError(
                f"machine_id='{machine_id}' day='{day}' 在分析窗口内没有有参考判定的首检记录。"
            )
        machine, peak_day = diagnosis.find_peak(cells)
        anomaly = diagnosis.drill_down(verified, machine, peak_day)
        overall = overall_summary(verified)
        flagged = diagnosis.flag_batches(
            diagnosis.batch_scores(verified, overall["fpr"]), z_threshold
        )
        cross_batch = diagnosis.pick_cross_machine_batch(flagged, anomaly.batches)
        try:
            shift = diagnosis.shift_effect(verified)
        except ValueError:  # 窗口太窄、某个班次没有样本时卡方检验无法计算
            shift = None

        data = {
            "peak_cell": {
                "machine": machine,
                "day": peak_day,
                "batches": anomaly.batches,
                "peer_machines": anomaly.peer_machines,
                "target_fp": anomaly.target_fp,
                "target_good": anomaly.target_good,
                "target_fpr": anomaly.target_fpr,
                "peer_fp": anomaly.peer_fp,
                "peer_good": anomaly.peer_good,
                "peer_fpr": anomaly.peer_fpr,
                "fisher_p": anomaly.fisher_p,
            },
            "comparison": anomaly.comparison[["group", "good", "fp", "fpr"]],
            "by_shift_on_peak_day": anomaly.by_shift[["shift", "good", "fp", "fpr"]],
            "brightness_compare": anomaly.brightness_compare.reset_index(names="group"),
            "brightness_by_3h": anomaly.brightness_bins,
            "target_fpr_by_3h": anomaly.target_bins.set_index("hour_bin")["fpr"],
            "peer_fpr_by_3h": anomaly.peer_bins.set_index("hour_bin")["fpr"],
            "flagged_batches": flagged[["batch_id", "good", "fp", "fpr", "z"]].head(5),
            "cross_machine_batch": cross_batch,
            "cross_machine_batch_profile": (
                diagnosis.batch_feature_profile(verified, cross_batch).reset_index(names="group")
                if cross_batch
                else None
            ),
            "night_shift_effect": shift,
        }
        figures = self._plots(
            include_plot,
            [
                (
                    "设备×日期良品误报率热力图",
                    "aoi_machine_day_heatmap.png",
                    lambda: aoi_plots.machine_day_heatmap(machine_day),
                ),
                (
                    f"{machine} {peak_day:%m-%d} 小时级误报率与亮度",
                    f"aoi_drilldown_{machine}_{peak_day:%Y-%m-%d}.png",
                    lambda: aoi_plots.anomaly_drilldown(anomaly),
                ),
            ],
        )
        summary = (
            f"{machine} 在 {peak_day:%Y-%m-%d} 良品误报率 {anomaly.target_fpr:.1%}，"
            f"同日同批平行机台 {'/'.join(anomaly.peer_machines) or '无'} 为 {pct(anomaly.peer_fpr)}"
            f"（Fisher p={anomaly.fisher_p:.1e}）；Z>{z_threshold:g} 的异常批次 {len(flagged)} 个"
            + (f"，排除本机批次后的跨机台批次 {cross_batch}" if cross_batch else "")
        )
        provenance = _aoi_provenance(
            self.paths,
            clean,
            verified,
            {"focus": {"machine": machine, "day": peak_day}, "z_threshold": z_threshold},
            definitions=[
                "同批对照：异常机台当天 vs 同日加工相同批次的其他机台，用 Fisher 精确检验比较误报率",
                "批次 Z 分数 = (批次 FPR - 总体 FPR) / sqrt(p0 (1 - p0) / 批次良品数)，反映整批偏离程度",
                "夜班效应：night 与其余班次的良品误报率做卡方检验",
            ],
            caveats=[
                "未指定 machine_id/day 时，目标格是误报率最高的（设备, 日期），不是人工指定的",
                "光源衰减、批次反光、班次差异都只是待现场确认的线索，统计显著不等于已证实根因",
            ],
        )
        return ToolEnvelope.ok("diagnose_aoi_anomalies", summary, data, figures, provenance)

    @_tool
    def inspect_aoi_review_model(
        self, target_recall: float = 0.98, include_plot: bool = True
    ) -> ToolEnvelope:
        """AOI 二次复判模型：验证集基线对比、按 Recall 目标选阈值、测试集减负率与 95% 置信区间、端到端保留率、反光批次漂移。

        Args:
            target_recall: 验证集上要求的真实缺陷召回率下限，默认 0.98（取值 0~1）。
            include_plot: 是否生成混淆矩阵与 PR 曲线图（需要重算模型，首次约几秒）。
        """
        if not 0 < target_recall <= 1:
            raise ToolError("target_recall 必须在 (0, 1] 之间")
        clean = self._clean()
        paths = self.paths
        # 默认目标且不要图：直接读流水线已落盘的指标，省掉训练；文件比数据旧就不信，重算。
        fast = (
            target_recall == review_model.TARGET_RECALL
            and not include_plot
            and paths.metrics.exists()
            and paths.metrics.stat().st_mtime >= paths.clean.stat().st_mtime
        )
        extras: dict[str, Any] = {}
        figures: list = []
        if fast:
            metrics = json.loads(paths.metrics.read_text())
        else:
            base = _cached(
                f"aoi-model:{paths.clean}",
                paths.clean,
                lambda: review_model.run_experiment(clean, include_leakage_demo=False),
            )
            result = _rethreshold(base, target_recall)
            # metrics_dict 里的目标 Recall 是模块常量；这里换过目标，必须如实改写，否则报告会写错口径。
            metrics = result.metrics_dict() | {"target_recall_on_valid": target_recall}
            extras = {
                "validation_baselines": result.baseline_table.reset_index(names="model"),
                "drift_glare_vs_rest": result.drift.reset_index(names="slice"),
            }
            figures = self._plots(
                include_plot,
                [
                    (
                        "复判模型测试集混淆矩阵",
                        "aoi_review_confusion.png",
                        lambda: aoi_plots.review_model_confusion(result),
                    ),
                    (
                        "PR 曲线与阈值权衡",
                        "aoi_pr_threshold_tradeoff.png",
                        lambda: aoi_plots.pr_curve_and_threshold_tradeoff(result),
                    ),
                ],
            )
        test = metrics["test"]
        summary = (
            f"{metrics['model']}，阈值 {metrics['chosen_threshold']}（验证集 Recall≥{target_recall:.0%}）："
            f"测试集人工复判减负 {test['workload_reduction']:.1%}，Recall {test['recall']:.1%}"
            f"（95% CI {test['recall_ci95'][0]:.1%}~{test['recall_ci95'][1]:.1%}），"
            f"端到端缺陷保留率 {test['end_to_end_defect_retention']:.1%}"
        )
        scope = {
            "target_recall": target_recall,
            "valid_start": review_model.VALID_START,
            "test_start": review_model.TEST_START,
            "metrics_source": "model_metrics.json" if fast else "run_experiment (valid/test split)",
        }
        provenance = _aoi_provenance(
            self.paths,
            clean,
            clean,
            scope,
            definitions=[
                "样本空间：AOI 报警且有参考判定的件；按产品首检日期做时间切分（训练 / 验证 / 测试），防数据泄漏",
                "阈值只在验证集上按 Recall 目标选取，测试集只评估一次；Recall 区间为 Clopper-Pearson 精确 95% 区间",
                "端到端保留率 = (AOI 抓获缺陷 - 复判模型误放缺陷) / 全量真实缺陷",
            ],
            caveats=[
                "反光漂移批次样本很少，不能据此估计漂移下的真实漏检率；上线后必须监控放行比例与输入分布",
            ],
        )
        return ToolEnvelope.ok(
            "inspect_aoi_review_model", summary, metrics | extras, figures, provenance
        )


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None or pd.isna(value) else f"{value:.{digits}%}"


# ---------------------------------------------------------------------------
# ChipTest
# ---------------------------------------------------------------------------

CHIP_DEFINITIONS = [
    "统计单位：每颗物理芯片 (lot, wafer, x, y) 的首测 (pass_no=1)",
    "FPY = 首测通过数 / 首测芯片总数；复测后良率取最后一次测试结果",
    "复测恢复率 = 复测后转好的芯片数 / 首测失败且被复测的芯片数",
]
CHIP_CAVEATS = ["数据为模拟 ATE 日志，不代表任何真实芯片或产线"]


def _filter_chip(first, lot_ids=None, stations=None):
    lots, boxes = _ids(lot_ids), _ids(stations)
    view = first
    if lots:
        view = view[view["lot_id"].isin(lots)]
    if boxes:
        view = view[view["station"].isin(boxes)]
    if view.empty:
        raise ToolError(
            f"没有匹配 lot_ids={lots or '全部'} stations={boxes or '全部'} 的芯片。"
            f"可用 lot：{sorted(first['lot_id'].unique())}，测试机：{sorted(first['station'].unique())}"
        )
    return view


def _build_pat_frame(first: pd.DataFrame, truth: pd.DataFrame | None) -> pd.DataFrame:
    """合格芯片的残差 PAT 与静态 6σ 基线得分（与 chiptest.report 同一口径，整份数据只算一次）。"""
    first_t = evaluation.attach_truth(first, truth) if truth is not None else first
    ok = parametric.passing_complete(first_t, [PAT_TARGET, *PAT_PREDICTORS, *PAT_STATIC_TESTS])
    by = ["lot_id", "station"]
    frame = ok[["lot_id", "wafer_id", "x", "y", "station", PAT_TARGET, *PAT_PREDICTORS]].assign(
        z_resid=parametric.residual_zscores(ok, PAT_TARGET, PAT_PREDICTORS, by),
        z_static=parametric.static_zscores(ok, PAT_STATIC_TESTS, by),
    )
    if truth is not None:
        frame["is_weak"] = ok["is_weak"].astype(bool)
    return frame


def load_chip(paths: ChipPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (清洗后全部记录, 全部首测记录, 测试项表)；按文件 mtime 缓存，工具和巡检共用。"""
    command = "uv run python -m chiptest.pipeline"
    clean_path = _require(paths.clean, paths.root, command)
    tests_path = _require(paths.tests, paths.root, command)
    clean, first = _cached(
        f"chip:{clean_path}",
        clean_path,
        lambda: (lambda c: (c, chip_data.first_pass(c)))(chip_data.load_clean(clean_path)),
    )
    tests = _cached(
        f"chip-tests:{tests_path}", tests_path, lambda: chip_data.load_tests(tests_path)
    )
    return clean, first, tests


class ChipTestTools(_ToolsBase):
    def __init__(self, history: History | None = None, output_root: Path | None = None):
        tools = [
            self.query_chip_yield,
            self.diagnose_chip_hotspots,
            self.analyze_chip_wafer_pat_efficiency,
        ]
        super().__init__("chiptest_tools", tools, history, output_root)

    def _load(self):
        return load_chip(self.chip_paths)

    def _truth(self) -> pd.DataFrame | None:
        path = self.chip_paths.truth
        if not path.exists():
            return None
        return _cached(f"chip-truth:{path}", path, lambda: evaluation.load_truth(path))

    def _provenance(self, clean, used, tests, scope, *, truth=False, definitions=(), caveats=()):
        sources = [
            file_source(self.chip_paths.clean, self.root, len(clean), len(used)),
            file_source(self.chip_paths.tests, self.root, len(tests)),
        ]
        scope = scope | {"truth_loaded": truth}
        if truth:
            sources.append(file_source(self.chip_paths.truth, self.root, len(self._truth())))
        return make_provenance(
            "chiptest",
            sources,
            scope,
            [*CHIP_DEFINITIONS, *definitions],
            [*CHIP_CAVEATS, *caveats],
        )

    @_tool
    def query_chip_yield(
        self,
        lot_ids: list[str] | None = None,
        stations: list[str] | None = None,
        include_plot: bool = True,
    ) -> ToolEnvelope:
        """芯片良率：指定 Lot / 测试机的首测良率 FPY、复测后最终良率、复测恢复率及首测失败硬 Bin Pareto。

        Args:
            lot_ids: Lot 列表，如 ["L04"]，留空表示全部。
            stations: 测试机列表，如 ["T02"]，留空表示全部。
            include_plot: 是否生成 Lot 良率分组柱状图。
        """
        clean, first_all, tests = self._load()
        first = _filter_chip(first_all, lot_ids, stations)
        overall = yield_analysis.overall(first)
        by_lot = yield_analysis.yield_by(first, "lot_id")
        data = {
            "overall": overall,
            "by_lot": by_lot,
            "by_station": yield_analysis.yield_by(first, "station"),
            "by_lot_station": yield_analysis.yield_by(first, ["lot_id", "station"]),
            "first_fail_bin_pareto": yield_analysis.bin_pareto(first).head(8),
        }
        figures = self._plots(
            include_plot,
            [
                (
                    "各 Lot 首测良率与复测后良率",
                    "chip_yield_by_lot.png",
                    lambda: chip_plots.yield_by_lot(SimpleNamespace(yield_by_lot=by_lot)),
                )
            ],
        )
        summary = (
            f"{overall['dies']:,} 颗首测芯片：FPY {overall['fpy']:.2%}，复测后良率 {overall['final_yield']:.2%}，"
            f"复测恢复率 {pct(overall['recovery_rate'])}"
        )
        provenance = self._provenance(
            clean,
            first,
            tests,
            {
                "lot_ids": _ids(lot_ids) or "all",
                "stations": _ids(stations) or "all",
                "wafer_id": "all",
            },
            caveats=[
                "复测后良率是最终出货口径，复测恢复偏高可能掩盖测试硬件缺陷，需结合归因工具判断"
            ],
        )
        return ToolEnvelope.ok("query_chip_yield", summary, data, figures, provenance)

    @_tool
    def diagnose_chip_hotspots(
        self,
        lot_ids: list[str] | None = None,
        p_max: float = 1e-6,
        min_drop: float = 0.03,
        shift_sigma: float = 0.6,
        std_ratio: float = 1.5,
        include_plot: bool = True,
    ) -> ToolEnvelope:
        """低良率归因：同 Lot 对照定位测试机 / site 热点，给出复测恢复指纹与待验证假设，并检查参数偏移、电源噪声与整批工艺偏移。

        Args:
            lot_ids: 只看这些 Lot，留空表示全部。
            p_max: 热点与参数异常的 Fisher / 检验 p 值阈值。
            min_drop: 热点 FPY 比同 Lot 其余芯片至少低多少（0.03 = 3 个百分点）。
            shift_sigma: 参数中位数偏移的稳健 σ 阈值。
            std_ratio: 参数离散度放大倍数阈值。
            include_plot: 是否生成 FPY 热力图与测试机参数箱线图。
        """
        clean, first_all, tests = self._load()
        lots = _ids(lot_ids)
        first = _filter_chip(first_all, lots)
        names = list(tests["name"])
        cont = chip_data.continuous_tests(tests)

        cells = attribution.flag_hotspots(
            attribution.peer_hotspots(first, ["lot_id", "station", "site"]), p_max, min_drop
        )
        stations = attribution.flag_hotspots(
            attribution.peer_hotspots(first, ["lot_id", "station"]), p_max, min_drop
        )
        # 参数效应按 Lot 独立计算（整批偏移要和其余 Lot 比），所以在全部数据上算一次并缓存，再按 lot_ids 过滤。
        station_effects, lot_effects = _cached(
            f"chip-effects:{self.chip_paths.clean}",
            self.chip_paths.clean,
            lambda: (
                parametric.station_effects(first_all, cont),
                parametric.lot_effects(first_all, cont),
            ),
        )
        station_flags = parametric.flag_station_effects(
            station_effects, shift_sigma, std_ratio, p_max
        )
        lot_flags = parametric.flag_lot_effects(lot_effects)
        if lots:
            station_flags = station_flags[station_flags["lot_id"].isin(lots)]
            lot_flags = lot_flags[lot_flags["lot_id"].isin(lots)]

        suspects, taken = [], set()

        def add(kind: str, lot: str, station: str, site: int | None, noisy: bool = False) -> None:
            mask = (first["lot_id"] == lot) & (first["station"] == station)
            if site is not None:
                mask &= first["site"] == site
            sig = attribution.signature(first, mask, names)
            hypothesis = attribution.hypothesis(sig, site_specific=site is not None, noisy=noisy)
            suspects.append(
                {
                    "kind": kind,
                    "lot_id": lot,
                    "station": station,
                    "site": site,
                    **sig,
                    "hypothesis": hypothesis,
                }
            )
            taken.add((lot, station))

        for _, row in cells.head(5).iterrows():
            add("site hotspot", row["lot_id"], row["station"], int(row["site"]))
        for _, row in stations.iterrows():
            if (row["lot_id"], row["station"]) not in taken:
                add("station hotspot", row["lot_id"], row["station"], None)
        for _, row in station_flags[station_flags["kind"] == "noise"].iterrows():
            if (row["lot_id"], row["station"]) not in taken:
                add("noise", row["lot_id"], row["station"], None, noisy=True)

        data = {
            "suspects": suspects,
            "site_hotspots": cells[
                ["lot_id", "station", "site", "dies", "fpy", "rest_fpy", "delta", "fisher_p"]
            ],
            "station_parametric_flags": station_flags[
                ["lot_id", "test", "station", "delta_sigma", "std_ratio", "kind"]
            ],
            "lot_process_shift": lot_flags,
        }
        figures = self._plots(
            include_plot,
            [
                (
                    "各 Lot × (测试机, site) 首测良率热力图",
                    "chip_fpy_heatmap.png",
                    lambda: chip_plots.fpy_heatmap(first),
                )
            ]
            + (
                [
                    (
                        "同 Lot 内各测试机参数分布",
                        "chip_station_parametrics.png",
                        lambda: chip_plots.station_parametrics(
                            first, SimpleNamespace(station_flags=station_flags)
                        ),
                    )
                ]
                if len(station_flags)
                else []
            ),
        )
        top = suspects[0] if suspects else None
        summary = (
            f"site 级热点 {len(cells)} 个，测试机级热点 {len(stations)} 个，参数异常 {len(station_flags)} 条，"
            f"整批偏移 Lot {sorted(lot_flags['lot_id'].unique())}"
            + (
                f"；首要线索 {top['lot_id']}/{top['station']}"
                + (f"/site{top['site']}" if top["site"] is not None else "")
                + f" FPY {top['fpy']:.1%}（同 Lot 其余 {top['rest_fpy']:.1%}），主要失败项 {top['top_test']}"
                if top
                else ""
            )
        )
        provenance = self._provenance(
            clean,
            first,
            tests,
            {
                "lot_ids": lots or "all",
                "stations": "all",
                "wafer_id": "all",
                "thresholds": {
                    "p_max": p_max,
                    "min_drop": min_drop,
                    "shift_sigma": shift_sigma,
                    "std_ratio": std_ratio,
                },
            },
            definitions=[
                "热点：(lot, 测试机[, site]) 的 FPY 与同 Lot 其余芯片比，Fisher 精确检验 p < p_max 且 FPY 至少低 min_drop",
                "参数效应用中位数 + MAD 稳健统计；整批工艺偏移要求同一 Lot 至少 3 个独立测试项偏移 ≥0.5σ（基线为其余全部 Lot）",
            ],
            caveats=[
                "热点归因只是待验证假设，需现场换针卡 / 用 Golden Unit 跨测试机对照确认，不是结论",
                "各测试机测的是不同晶圆，晶圆间差异会带来约 0.3~0.45σ 的假偏移",
            ],
        )
        return ToolEnvelope.ok("diagnose_chip_hotspots", summary, data, figures, provenance)

    @_tool
    def analyze_chip_wafer_pat_efficiency(
        self,
        section: str = "all",
        lot_id: str = "",
        wafer_id: str = "",
        pat_k: float = 3.5,
        drop_candidates: list[str] | None = None,
        include_plot: bool = True,
    ) -> ToolEnvelope:
        """晶圆空间集群、稳健 Cpk 与残差 PAT 离群筛选、测试时间占比与顺序优化 / 删项 What-If。

        Args:
            section: 分析章节，取值 all / wafer（晶圆图与径向良率）/ pat（Cpk 与残差 PAT）/ efficiency（测试效率）。
            lot_id: 限定 Lot，如 "L03"；wafer 章节指定 wafer_id 时必须同时给出。
            wafer_id: 要看的晶圆号，如 "07"；留空时自动选集群最显著的那片。
            pat_k: 残差 PAT 的离群阈值（稳健 σ 的倍数），默认 3.5。
            drop_candidates: efficiency 章节要整体评估删除的测试项名；留空则逐个评估冗余候选。
            include_plot: 是否生成图表。
        """
        if section not in {"all", "wafer", "pat", "efficiency"}:
            raise ToolError("section 取值应为 all / wafer / pat / efficiency")
        clean, first_all, tests = self._load()
        lot = lot_id.strip().upper()
        wafer_key = wafer_id.strip().zfill(2) if wafer_id.strip() else ""
        if wafer_key and not lot:
            raise ToolError("指定 wafer_id 时必须同时指定 lot_id")
        first = _filter_chip(first_all, [lot] if lot else None)
        truth = self._truth()
        data: dict[str, Any] = {}
        specs: list[tuple[str, str, Callable[[], Figure]]] = []
        parts: list[str] = []

        if section in ("all", "wafer"):
            # 置换检验约 3 秒，整份数据只算一次；逐片独立，所以先算全量再按 lot 过滤。
            scan = _cached(
                f"chip-scan:{self.chip_paths.clean}",
                self.chip_paths.clean,
                lambda: wafer.scan_wafers(first_all),
            )
            if lot:
                scan = scan[scan["lot_id"] == lot]
            clusters = scan[scan["flagged"]]
            pick = None
            if wafer_key:
                chosen = scan[scan["wafer_id"] == wafer_key]
                if chosen.empty:
                    raise ToolError(f"{lot} 没有 {wafer_key} 号晶圆")
                pick = chosen.iloc[0]
            elif len(clusters):
                pick = clusters.iloc[0]
            radial = wafer.radial_yield(first)
            data["wafer"] = {
                "flagged_clusters": clusters.head(5),
                "selected_wafer": pick,
                "radial_yield": radial,
            }
            specs.append(
                (
                    "等面积分环良率（1=圆心，5=边缘）",
                    "chip_radial_yield.png",
                    lambda: chip_plots.radial_yield(SimpleNamespace(radial=radial)),
                )
            )
            if pick is not None:
                lot_key, wid = pick["lot_id"], pick["wafer_id"]
                specs.append(
                    (
                        f"{lot_key} W{wid} 晶圆图",
                        f"chip_wafer_map_{lot_key}_W{wid}.png",
                        lambda: chip_plots.single_wafer_map(first_all, lot_key, wid),
                    )
                )
                parts.append(
                    f"{lot_key} W{wid} 最大相连失败集群 {int(pick['largest_cluster'])} 颗"
                    f"（随机预期约 {pick['expected_cluster']:.1f}，置换检验 p={pick['perm_p']:.3f}"
                    f"，{'超出' if pick['flagged'] else '未超出'}随机预期）"
                )
            else:
                parts.append("没有晶圆的失败集群超出随机预期")

        if section in ("all", "pat"):
            frame = _cached(
                f"chip-pat:{self.chip_paths.clean}:{truth is not None}",
                self.chip_paths.clean,
                lambda: _build_pat_frame(first_all, truth),
            )
            if lot:
                frame = frame[frame["lot_id"] == lot]
            flagged, static = frame["z_resid"] > pat_k, frame["z_static"] > 6
            pat = {
                "passing_dies": len(frame),
                "residual": {"k": pat_k, "flagged": int(flagged.sum())},
                "static_k6": {"flagged": int(static.sum())},
            }
            if "is_weak" in frame:
                pat["residual"] |= evaluation.pat_evaluation(flagged, frame["is_weak"])
                pat["static_k6"] |= evaluation.pat_evaluation(static, frame["is_weak"])
                data["overkill_escape"] = evaluation.overkill_escape(
                    evaluation.attach_truth(first, truth)
                ).iloc[0]
            data["pat"] = pat
            data["robust_cpk"] = parametric.cpk_table(first, tests, by=None).iloc[0]
            specs.append(
                (
                    "合格芯片的漏电残差 PAT",
                    "chip_pat_residual.png",
                    lambda: chip_plots.pat_residual(SimpleNamespace(pat_frame=frame)),
                )
            )
            parts.append(
                f"合格芯片 {len(frame):,} 颗，残差 PAT (k={pat_k:g}) 标出 {pat['residual']['flagged']} 颗，"
                f"静态 6σ 标出 {pat['static_k6']['flagged']} 颗"
            )

        if section in ("all", "efficiency"):
            summary_table = efficiency.per_test_summary(first, tests)
            redundancy = efficiency.redundancy_candidates(summary_table)
            order = efficiency.order_optimization(first, tests)
            unknown = sorted(set(drop_candidates or []) - set(tests["name"]))
            if unknown:
                raise ToolError(f"未知测试项 {unknown}，可用：{list(tests['name'])}")
            drops = [drop_candidates] if drop_candidates else [[t] for t in redundancy["test"]]
            data["efficiency"] = {
                "per_test": summary_table,
                "redundancy_candidates": redundancy,
                "order_optimization": order,
                "drop_what_if": [efficiency.drop_candidates_saving(first, tests, d) for d in drops],
            }
            specs.append(
                (
                    "测试时间占比与独有失败数",
                    "chip_test_efficiency.png",
                    lambda: chip_plots.efficiency_fig(SimpleNamespace(efficiency=summary_table)),
                )
            )
            top_time = summary_table.sort_values("time_ms", ascending=False).iloc[0]
            parts.append(
                f"改测试顺序只省 {order['saving']:.1%}（遇失败即停口径），耗时最长的 {top_time['test']} 占 {top_time['time_share']:.0%}"
            )

        provenance = self._provenance(
            clean,
            first,
            tests,
            {
                "lot_ids": [lot] if lot else "all",
                "stations": "all",
                "wafer_id": wafer_key or "auto",
                "section": section,
            },
            truth=truth is not None and section in ("all", "pat"),
            definitions=[
                "晶圆集群：失败芯片 8 邻接最大连通块，在同环同 site 内置换标签 500 次得到随机基线",
                "残差 PAT：每个 (lot, 测试机) 稳健回归 ln(IDD_STANDBY) ~ SCAN_FMAX + IDD_ACTIVE，残差稳健 z 超过 k 即标出",
                "测试效率按遇失败即停口径估算期望耗时；冗余候选来自独有失败与覆盖重叠",
            ],
            caveats=[
                "过杀 / 漏测 / PAT 精度召回仅模拟 truth.csv 可得，真实产线只能靠复测、可靠性试验与客退间接估计",
                "冗余测试项只是 DFT / 测试方案评审的候选清单，必须回到故障模型和覆盖率确认后才能删",
            ],
        )
        return ToolEnvelope.ok(
            "analyze_chip_wafer_pat_efficiency",
            "；".join(parts),
            data,
            self._plots(include_plot, specs),
            provenance,
        )


# ---------------------------------------------------------------------------
# QPSK：通信链路仿真，没有生产时间戳，溯源写实验参数而不是时间范围
# ---------------------------------------------------------------------------

QPSK_DEFINITIONS = [
    "仿真 BER = bit_errors / total_bits",
    "零误码 95% 单侧上限 = 1 - 0.05^(1 / total_bits)",
]
QPSK_CAVEATS = [
    "理想相干 Gray QPSK + AWGN，无载波/定时误差、无信道编码",
    "高信噪比零误码不等于无误码，须结合总比特数与 95% 上限解读；个位数误码的点相对波动很大",
]
MAX_QPSK_BITS = 1_000_000


def _qpsk_rows(table: pd.DataFrame) -> dict[str, Any]:
    """零误码点与单次误码点的有限样本解释：文字由代码生成，不让模型自己估。"""
    notes = []
    for _, r in table[table["bit_errors"] == 0].iterrows():
        notes.append(
            f"{int(r['eb_n0_db'])} dB 零误码：真实 BER 不等于 0，只能说在 {int(r['total_bits']):,} 比特下，"
            f"95% 置信 BER ≤ {r['zero_error_upper_95']:.2e}"
        )
    for _, r in table[table["bit_errors"] == 1].iterrows():
        notes.append(
            f"{int(r['eb_n0_db'])} dB 仅 1 个误码：仿真 BER {r['simulated_ber']:.1e} 与理论 {r['theory_ber']:.1e} "
            "的差距是稀有事件的有限样本波动，应增加比特数或换随机种子复验"
        )
    return {"rows": table, "notes": notes}


class QpskTools(_ToolsBase):
    def __init__(self, history: History | None = None, output_root: Path | None = None):
        tools = [self.query_qpsk_ber_baseline, self.run_qpsk_simulation]
        super().__init__("qpsk_tools", tools, history, output_root)

    def _qpsk_provenance(self, sources, scope, definitions=(), caveats=()):
        scope = {"channel": "AWGN ideal coherent Gray QPSK"} | scope
        return make_provenance(
            "qpsk", sources, scope, [*QPSK_DEFINITIONS, *definitions], [*QPSK_CAVEATS, *caveats]
        )

    @_tool
    def query_qpsk_ber_baseline(
        self, eb_n0_min: int = 0, eb_n0_max: int = 12, include_plot: bool = True
    ) -> ToolEnvelope:
        """读取默认 QPSK BER 仿真结果，对照理论曲线，解释高信噪比零误码的 95% 上限与稀有误码的采样波动。

        Args:
            eb_n0_min: Eb/N0 下限（dB，整数），默认 0。
            eb_n0_max: Eb/N0 上限（dB，整数），默认 12。
            include_plot: 是否生成 BER 曲线图。
        """
        path = _require(
            self.root / "reports" / "qpsk" / "qpsk_ber.csv",
            self.root,
            "uv run python -m qpsk.pipeline",
        )
        table = pd.read_csv(path)
        if table["eb_n0_db"].tolist() != qpsk.EB_N0_DB.tolist():
            raise ToolError("基线 CSV 的 Eb/N0 网格不是默认的 0~12 dB，请重新运行 qpsk.pipeline")
        view = table[table["eb_n0_db"].between(eb_n0_min, eb_n0_max)]
        if view.empty:
            raise ToolError(
                f"Eb/N0 区间 [{eb_n0_min}, {eb_n0_max}] dB 内没有数据，可用范围 0~12 dB"
            )
        n_bits = int(table["total_bits"].iloc[0])
        figures = []
        if include_plot:
            png = self._fig_path("qpsk_ber_baseline.png")
            qpsk.save_ber_plot(
                png, table["bit_errors"].to_numpy(), n_bits, qpsk.zero_error_upper_95(n_bits)
            )
            figures = [
                {"title": "默认 QPSK BER 曲线（对照理论）", "path": rel_path(png, self.root)}
            ]
        data = _qpsk_rows(view)
        summary = (
            f"每点 {n_bits:,} 比特，{eb_n0_min}~{eb_n0_max} dB 共 {len(view)} 点；"
            f"零误码点 {view.loc[view['bit_errors'] == 0, 'eb_n0_db'].astype(int).tolist()}，"
            f"单次误码点 {view.loc[view['bit_errors'] == 1, 'eb_n0_db'].astype(int).tolist()}"
        )
        provenance = self._qpsk_provenance(
            [file_source(path, self.root, len(table), len(view))],
            {
                "bits_per_point": n_bits,
                "seed": "CSV 不记录种子（qpsk.pipeline 默认 2026）",
                "eb_n0_db": [eb_n0_min, eb_n0_max],
                "noise_scale": 1.0,
            },
        )
        return ToolEnvelope.ok("query_qpsk_ber_baseline", summary, data, figures, provenance)

    @_tool
    def run_qpsk_simulation(
        self,
        bits_per_point: int = 40_000,
        seed: int = 2026,
        noise_scale: float = 1.0,
        include_plot: bool = True,
    ) -> ToolEnvelope:
        """自定义每点比特数、随机种子或噪声功率缩放系数重新仿真 QPSK（如 noise_scale=2 验证曲线右移约 3 dB）。

        Args:
            bits_per_point: 每个 Eb/N0 点的比特数，必须是不超过 1,000,000 的正偶数。
            seed: 随机种子（非负整数）。
            noise_scale: 噪声功率 N0 的缩放系数（>0）；2.0 等价于信噪比下降 3 dB。
            include_plot: 是否生成 BER 曲线与星座图。
        """
        if bits_per_point <= 0 or bits_per_point % 2 or bits_per_point > MAX_QPSK_BITS:
            raise ToolError(f"bits_per_point 必须是不超过 {MAX_QPSK_BITS:,} 的正偶数")
        if seed < 0:
            raise ToolError("seed 必须是非负整数")
        if noise_scale <= 0:
            raise ToolError("noise_scale 必须大于 0")
        table = qpsk.simulate_qpsk(bits_per_point, seed, noise_scale=noise_scale)
        csv_path = self._fig_path("qpsk_ber_sim.csv")
        table.to_csv(csv_path, index=False)
        shift_db = float(10 * np.log10(noise_scale))
        # 噪声功率放大 k 倍 ≈ 把理论曲线整体右移 10·log10(k) dB：同一行里给出移位后的理论值，方便对照。
        table = table.assign(
            theory_ber_at_shifted_snr=qpsk.theoretical_ber(table["eb_n0_db"].to_numpy() - shift_db)
        )
        figures = []
        if include_plot:
            ber_png = self._fig_path("qpsk_ber_sim.png")
            qpsk.save_ber_plot(
                ber_png,
                table["bit_errors"].to_numpy(),
                bits_per_point,
                qpsk.zero_error_upper_95(bits_per_point),
            )
            sample, plot_rng = qpsk.constellation_sample(bits_per_point, seed)
            const_png = self._fig_path("qpsk_constellation_sim.png")
            qpsk.save_constellation(const_png, sample, plot_rng, noise_scale)
            figures = [
                {
                    "title": "仿真 BER 曲线（线为标称理论曲线）",
                    "path": rel_path(ber_png, self.root),
                },
                {"title": "接收星座图（0 dB / 8 dB）", "path": rel_path(const_png, self.root)},
            ]
        data = _qpsk_rows(table) | {"expected_right_shift_db": shift_db}
        summary = (
            f"每点 {bits_per_point:,} 比特，种子 {seed}，noise_scale={noise_scale:g}"
            f"（预期曲线右移 {shift_db:.2f} dB）；零误码点 "
            f"{table.loc[table['bit_errors'] == 0, 'eb_n0_db'].astype(int).tolist()}"
        )
        provenance = self._qpsk_provenance(
            [file_source(csv_path, self.root, len(table))],
            {
                "bits_per_point": bits_per_point,
                "seed": seed,
                "eb_n0_db": [int(qpsk.EB_N0_DB[0]), int(qpsk.EB_N0_DB[-1])],
                "noise_scale": noise_scale,
            },
            definitions=[
                "noise_scale 乘在噪声功率 N0 上，理论曲线移位量 = 10·log10(noise_scale) dB"
            ],
        )
        return ToolEnvelope.ok("run_qpsk_simulation", summary, data, figures, provenance)
