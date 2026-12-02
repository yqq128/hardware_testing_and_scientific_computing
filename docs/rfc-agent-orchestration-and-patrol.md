# RFC：质量工程 Agent 编排与主动巡检系统工程规范（精简实习版）

- **状态**：Approved for Implementation
- **日期**：2026-11-29
- **前置架构决策**：[`docs/adr-agent.md`](adr-agent.md)
- **直接参考实现**：`/Users/Phil/Workspace/Study/AI/email-agent`（复用其 4 文件极简 Agno 编排、内聚 `Toolkit`、`LocalSkills` 渐进式模板加载、YAML `${ENV_VAR}` 校验与 Streamlit 交互结构）

---

## 1. 目标与边界

### 1.1 目标（Goals）

1. **自然语言分析与报告草稿自动化（特性 1）**
   - 工程师输入自然语言问题（CLI 或 Streamlit 页面），Agent 自动识别目标方向（AOI / ChipTest / QPSK）、调用确定性工具，输出 **图表 + 结论草稿 + 代码硬生成的溯源卡片**。
   - 通过 Agno `LocalSkills` 优先跑通 **AOI 日报、AOI/ChipTest 周报、专项异常摘要** 的一键生成与落盘。
2. **主动巡检 Agent（特性 2：「问题找人」）**
   - 针对具备时序/批次语义的 **`aoi`（按天）** 与 **`chiptest`（按 Lot）** 执行确定性规则扫描；
   - **0 异常时不调用 LLM**（仅记录心跳）；发现新异常时自动唤醒 Agent 调用下钻工具出图并产出异常通报 Markdown（可选经 SMTP 发邮件）；
   - 支持 `--as-of` / `--replay` 历史回放，在本地静态模拟数据上完整重现「日常静默 → 异常主动报警」闭环。
3. **面向大学生实习的可读性与零破坏集成**
   - 全部新增业务代码收敛在 **5 个扁平 Python 文件**（总计约 800–1,000 行），关键框架机制配中文教学注释；
   - 不改动 `aoi/`、`chiptest/` 既有函数签名与产物路径，既有全部单元测试与 Notebook 一致性测试保持 100% 通过。

### 1.2 非目标（Non-Goals）

- 不引入 SQLite/PostgreSQL 状态表、UUIDv7、复杂告警工单状态机（`ack/resolve`）、常驻 `daemon` / `launchd` 或多通道 Webhook。
- 不将静态数值仿真 `qpsk` 纳入定时质量巡检（`qpsk` 仅作为交互式实验探索工具）。
- 不为本地只读查询引入阻塞式 HITL 表单暂停。

---

## 2. 总体架构与工作流

### 2.1 极简模块架构图

```mermaid
flowchart LR
    subgraph Entry["交互与触发入口"]
        CLI["CLI: mqe_agent/agent.py（问答 / REPL / 一键报告）"]
        PATROL["Patrol: mqe_agent/patrol.py（--as-of / --replay 巡检）"]
        WEB["Streamlit: pages/5_智能助手与巡检.py"]
    end

    subgraph Core["mqe_agent 编排核心 (借鉴 email-agent)"]
        AG["Agno Agent（OpenAIChat + 原生 reasoning_content）"]
        SK["Agno LocalSkills（get_skill_instructions / reference）"]
        TK["领域 Toolkit：AoiTools(3) / ChipTestTools(3) / QpskTools(2)"]
    end

    subgraph Existing["既有确定性计算与绘图模块 (只读复用)"]
        M_AOI["aoi/*"]
        M_CHIP["chiptest/*"]
        M_QPSK["qpsk/pipeline.py"]
    end

    subgraph Storage["磁盘文件：配置 / 模板 / 数据源 / 隔离输出"]
        SKILL_FILES[("skills/engineering-reporting/（SKILL.md + 4 套模板）")]
        RULE_FILE[("config/patrol_rules.yaml（巡检阈值）")]
        DATA_FILES[("data/processed/*.csv 与 reports/qpsk/qpsk_ber.csv")]
        OUT_AGENT[("reports/agent/（隔离图表与报告草稿）")]
        OUT_PATROL[("reports/patrol/（runs.jsonl 与告警图文）")]
    end

    CLI --> AG
    WEB --> AG
    WEB --> PATROL

    RULE_FILE -.读取阈值.-> PATROL
    PATROL -->|"1. 纯 Python 规则检查"| M_AOI & M_CHIP
    PATROL -->|"2. 仅发现新异常时唤醒"| AG
    PATROL -.去重与写心跳/告警.-> OUT_PATROL

    AG -->|"按需读取报告结构"| SK
    SKILL_FILES -.加载 Markdown 模板.-> SK

    AG -->|"调用工具取数算绘"| TK
    TK --> M_AOI & M_CHIP & M_QPSK
    DATA_FILES -.只读加载.-> M_AOI & M_CHIP & M_QPSK
    TK -.写隔离图表（不覆盖基线）.-> OUT_AGENT
```

### 2.2 两条核心链路时序

1. **交互式问答 / 日报周报链路**：
   - 调用前清空各 `Toolkit.history` → `agent.run(prompt)` → LLM 按需调用 `get_skill_reference("engineering-reporting", ...)` 读取报告结构，并调用 `AoiTools` / `ChipTestTools` / `QpskTools`；
   - 每个工具执行现有确定性计算、将 PNG 保存至 `reports/agent/<run_id>/`，构造 `ToolEnvelope` 追加到 `self.history` 并序列化为 JSON 字符串返回给 LLM；
   - LLM 输出结论草稿；CLI / Streamlit 直接从 `Toolkit.history` 取出图片路径与 `provenance` 渲染图表和「数据溯源卡片」（不依赖 LLM 转述，零遗漏）。
2. **主动巡检链路（Rule-First, LLM-On-Anomaly）**：
   - `patrol.py` 读取 `config/patrol_rules.yaml` 与历史记录 `reports/patrol/runs.jsonl`；
   - 调用确定性检查函数扫描目标日期（AOI）或目标批次（ChipTest）；
   - 若无越界项，或越界项的 `dedup_key` 已存在于 `runs.jsonl`（未传 `--force`）：追加一行 `{"status": "ok", "llm_invoked": false, ...}` 到 `runs.jsonl` 后直接结束；
   - 若存在新越界项：构造结构化异常摘要喂给 `agent.run(...)`，Agent 自动调用 `diagnose_*` 下钻出图、套用 `patrol-alert.md` 生成 `reports/patrol/<scope>_alert.md`，最后追加一行 `{"status": "alerted", "llm_invoked": true, ...}` 到 `runs.jsonl`（若配置了邮箱与收件人，可选经 SMTP 发送）。

---

## 3. 目录与文件规划（5 个核心代码文件）

```text
apple-mqe-interview/
├── .env.example                            # 模型配置（OPENAI_API_KEY / BASE / MODEL）及可选邮箱密钥
├── config/
│   ├── patrol_rules.yaml                   # AOI 与 ChipTest 巡检阈值配置（进 Git，实习生可直接改）
│   └── mailboxes.example.yaml              # 可选：与 email-agent 同构的发信配置模板（进 Git）
├── skills/
│   └── engineering-reporting/              # Agno LocalSkills 报告模板目录
│       ├── SKILL.md                        # 场景选择表 + 严禁编造数字/保留口径铁律
│       └── references/
│           ├── daily-report.md             # AOI 每日质量简报模板
│           ├── weekly-report.md            # AOI / ChipTest 周期汇总周报模板
│           ├── anomaly-brief.md            # 单点异常排查摘要模板
│           └── patrol-alert.md             # 主动巡检异常通报模板
├── mqe_agent/
│   ├── __init__.py
│   ├── provenance.py                       # ① ToolEnvelope/Provenance 构造 + YAML ${ENV} 配置读取 (~120 行)
│   ├── tools.py                            # ② AoiTools(3) + ChipTestTools(3) + QpskTools(2) 薄封装 (~320 行)
│   ├── agent.py                            # ③ 模型/Skills/Agent 组装 + 问答与报告 CLI 入口 (~180 行)
│   └── patrol.py                           # ④ 确定性巡检评估 + 异常唤醒 Agent + runs.jsonl + 回放 CLI (~220 行)
├── pages/
│   └── 5_智能助手与巡检.py                 # ⑤ 双 Tab Streamlit 页面（含面向初学者的框架中文注释，~190 行）
├── reports/
│   ├── agent/                              # .gitignore：对话与自动报告产出的图表和 Markdown
│   └── patrol/                             # .gitignore：runs.jsonl、告警简报与巡检下钻图
└── tests/
    ├── test_agent_tools.py                 # 8 个工具的确定性数值、图片隔离与溯源完整性单测（零 LLM）
    ├── test_patrol.py                      # 正常日 0 LLM、异常日检出、去重、回放与 Skills 规范校验单测
    └── test_agent_page.py                  # pages/5_智能助手与巡检.py 的 Streamlit AppTest
```

---

## 4. 溯源信封与配置契约（`mqe_agent/provenance.py`）

### 4.1 统一工具返回信封 `ToolEnvelope`

所有工具方法统一返回 `json.dumps(envelope, ensure_ascii=False)`（遇到缺文件或空筛选时返回 `status="error"` 及具体恢复命令，不抛未捕获异常）：

```python
@dataclass(frozen=True)
class ToolEnvelope:
    status: str                  # "ok" | "error"
    tool: str                    # 工具函数名
    summary: str                 # 一句话确定性结果摘要
    data: dict[str, Any]         # 结构化指标字典（NaN 统一转为 None）
    figures: list[dict[str, str]]  # [{"title": "...", "path": "reports/agent/.../xxx.png"}]
    provenance: dict[str, Any]   # 代码层硬生成的溯源元数据
```

### 4.2 分域 `provenance` 字段规范

| 字段 | AOI（时序质检表） | ChipTest（批次测试表） | QPSK（通信链路仿真） |
| --- | --- | --- | --- |
| `domain` | `"aoi"` | `"chiptest"` | `"qpsk"` |
| `sources` | `data/processed/aoi_clean.csv`（含总行数、本次过滤后行数、文件修改时间） | `data/processed/chip_parts.csv`、`chip_tests.csv`（及是否加载 `truth.csv`） | `reports/qpsk/qpsk_ber.csv` 或本次新生成的仿真 CSV |
| `scope` | `{"start_date": "2026-10-12", "end_date": "2026-10-18", "lines": [...], "machines": [...], "shifts": [...]}` | `{"lot_ids": ["L04"], "stations": ["T02"], "wafer_id": "all"}` | `{"bits_per_point": 40000, "seed": 2026, "eb_n0_db": [0, 12], "noise_scale": 1.0, "channel": "AWGN ideal coherent Gray QPSK"}` |
| `metric_definitions` | 如 `["统计单位：每件产品首检 (is_first_pass=True) 且有参考判定", "良品误报率 FPR = FP / (FP + TN)"]` | 如 `["统计单位：每颗物理芯片首测 (pass_no=1)", "FPY = 首测通过数 / 首测芯片总数", "复测恢复率 = 复测转好数 / 首测失败且复测数"]` | 如 `["仿真 BER = bit_errors / total_bits", "零误码 95% 单侧上限 = 1 - 0.05^(1 / total_bits)"]` |
| `caveats` | 标明模拟数据全量 `reference_result` 与真实产线仅复判报警件的差异；当 `first_pass_only=False` 时强提示复测重复计数风险 | 标明热点归因仅为待验证假设（需现场换针卡/Golden Unit 确认）；`overkill/escape` 仅模拟 `truth.csv` 可得 | 标明高信噪比零误码不等于绝对无误码，须结合总比特数与置信上限解读 |

### 4.3 YAML 配置加载辅助

直接移植 `email-agent/mailbox_config.py` 的两项防坑设计：
1. `${ENV_VAR}` 占位符由正则展开，环境变量未设置或为空时立即抛 `ConfigError`（快速失败，不静默运行）；
2. 所有字符串语义字段统一做 `str(...)` 转换（防止 YAML 把纯数字名称如 `163` 或 `07` 号晶圆解析为 `int`）。

---

## 5. 3 域 8 工具详细规格（`mqe_agent/tools.py`）

三个 `Toolkit` 共享一套轻量历史记录列表 `history: list[dict]`（每次 `run_query` 前自动清空），内部按 `(path, mtime)` 懒加载缓存 DataFrame。画图时统一设置 `matplotlib.use("Agg")` 并将图片写入本次运行专属子目录。

### 5.1 `AoiTools`（3 个工具）

1. **`query_aoi_overview(start_date: str = "", end_date: str = "", line_ids: list[str] | None = None, machine_ids: list[str] | None = None, shifts: list[str] | None = None, first_pass_only: bool = True, include_plot: bool = True) -> str`**
   - **底层复用**：`aoi.data.load_clean`、`aoi.metrics.overall_summary`、`aoi.metrics.rollup`、`aoi.plots.daily_false_positives`、`aoi.plots.fpr_by_machine`。
   - **返回内容**：筛选范围内的总检测数、报警数、已复判报警中的误报占比（真实产线可得口径）、以及带 `has_reference` 的 FPR / Recall / Precision（标注模拟真值口径）、按日与按设备汇总表；`include_plot=True` 时产出每日误报双轴图与各机台 FPR 对比图。
2. **`diagnose_aoi_anomalies(start_date: str = "", end_date: str = "", machine_id: str = "", day: str = "", z_threshold: float = 4.0, include_plot: bool = True) -> str`**
   - **底层复用**：`aoi.diagnosis.machine_day_table`、`find_peak`、`drill_down`、`batch_scores`、`flag_batches`、`pick_cross_machine_batch`、`batch_feature_profile`、`shift_effect` 及 `aoi.plots.machine_day_heatmap`、`anomaly_drilldown`。
   - **返回内容**：未指定 `(machine_id, day)` 时自动定位峰值异常格并下钻（默认数据下即 `M03 @ 2026-10-14`），返回同日同批平行机台 Fisher 精确检验 `p` 值、3 小时分桶亮度衰减对比、Z > `z_threshold` 的异常批次与光学特征画像（`B081` 反光）、夜班卡方检验结果及热力图 + 双轴下钻图。
3. **`inspect_aoi_review_model(target_recall: float = 0.98, include_plot: bool = True) -> str`**
   - **底层复用**：`target_recall == 0.98` 且无需重跑图片时优先快读 `model_metrics.json`；否则调用 `aoi.review_model.run_experiment(clean, include_leakage_demo=False)`（若调整 `target_recall`，仅在验证集 `valid_sweep` 上调用 `choose_threshold`，严禁触碰测试集调参）及 `aoi.plots.review_model_confusion`、`pr_curve_and_threshold_tradeoff`。
   - **返回内容**：候选模型验证集 PR-AUC 对比、选定阈值、测试集人工复判减负率、Recall 及 Clopper-Pearson 95% 置信区间、端到端缺陷保留率与 `L03 @ 10-27` 反光漂移批次表现。

### 5.2 `ChipTestTools`（3 个工具）

1. **`query_chip_yield(lot_ids: list[str] | None = None, stations: list[str] | None = None, include_plot: bool = True) -> str`**
   - **底层复用**：`chiptest.yield_analysis.overall`、`yield_by`、`bin_pareto`、`chiptest.plots.yield_by_lot`。
   - **返回内容**：首测芯片数、首测良率 FPY、复测后最终良率、复测恢复率、按 Lot / 测试机分组明细、首测失败硬 Bin Pareto 表及 Lot 良率分组柱状图。
2. **`diagnose_chip_hotspots(lot_ids: list[str] | None = None, p_max: float = 1e-6, min_drop: float = 0.03, shift_sigma: float = 0.6, std_ratio: float = 1.5, include_plot: bool = True) -> str`**
   - **底层复用**：`chiptest.attribution`（`peer_hotspots`、`flag_hotspots`、`signature`、`hypothesis`）、`chiptest.parametric`（`station_effects`、`flag_station_effects`、`lot_effects`、`flag_lot_effects`）、`chiptest.plots`（`fpy_heatmap`、`station_parametrics`）。
   - **返回内容**：显著低良率 `(lot, station, site)` 与 `(lot, station)` 热点、主要失败项与复测恢复指纹、自动推导的待验证假设（接触不良 / 电源噪声 / 时序偏移）与现场核查动作、整批多测试项偏移 Lot（如 `L07`），配 FPY 热力图与机台参数箱线图。
3. **`analyze_chip_wafer_pat_efficiency(section: str = "all", lot_id: str = "", wafer_id: str = "", pat_k: float = 3.5, drop_candidates: list[str] | None = None, include_plot: bool = True) -> str`**
   - **底层复用**：按 `section`（`"all"` | `"wafer"` | `"pat"` | `"efficiency"`）按需调用 `chiptest.wafer`（置换检验空间集群 + 等面积 5 环径向良率）、`chiptest.parametric`（稳健 Cpk + 残差 PAT vs 静态 6σ）+ `chiptest.evaluation`（有 `truth.csv` 时附过杀/漏测与 PAT 精度召回）、`chiptest.efficiency`（测试耗时占比、冗余候选、贪心顺序优化、删项 What-If）及对应图表（`wafer_maps` / `single_wafer_map` / `radial_yield` / `pat_residual` / `efficiency_fig`）。

### 5.3 `QpskTools`（2 个工具）

先在 `qpsk/pipeline.py` 中将核心仿真计算提取为无副作用函数 `simulate_qpsk(bits: int = 400_000, seed: int = 2026, eb_n0_db: np.ndarray = EB_N0_DB, noise_scale: float = 1.0) -> pd.DataFrame`（`noise_scale` 作用于噪声功率 $N_0$，默认 `1.0` 与原逻辑逐比特一致，`main()` 直接复用该函数）。

1. **`query_qpsk_ber_baseline(eb_n0_min: int = 0, eb_n0_max: int = 12, include_plot: bool = True) -> str`**
   - **底层复用**：读取 `reports/qpsk/qpsk_ber.csv` 与 `qpsk.pipeline.theoretical_ber`。
   - **返回内容**：指定信噪比区间内的逐点总比特数、误码数、仿真 BER、理论 BER、零错误点 95% 单侧上限，自动指出零误码点（如 11 dB）与单次偶发误码点（如 12 dB）的有限样本统计含义。
2. **`run_qpsk_simulation(bits_per_point: int = 40000, seed: int = 2026, noise_scale: float = 1.0, include_plot: bool = True) -> str`**
   - **参数校验**：`bits_per_point` 必须为正偶数且 `<= 1_000_000`，`noise_scale > 0`。
   - **底层复用**：`qpsk.pipeline.simulate_qpsk`、`save_ber_plot`、`save_constellation`，输出至 `reports/agent/<run_id>/`。
   - **教学实验亮点**：支持直接回答 [`docs/adr-qpsk.md`](adr-qpsk.md) 第 5 周经典实验——改小样本量观察高信噪比波动，或设 `noise_scale=2.0` 观察噪声功率翻倍导致 BER 曲线整体右移约 3 dB。

---

## 6. Agno 编排、报告 Skills 与 CLI（`mqe_agent/agent.py`）

### 6.1 Agent 构造与 Prompt 约束

```python
def create_agent(*, output_root: Path | None = None, model: OpenAIChat | None = None) -> tuple[Agent, list[dict]]:
    """构建挂载三域 8 工具与报告技能的 Agno Agent，并返回共享的工具调用记录列表。"""
```

System `instructions` 核心规则（精炼不啰嗦）：
1. **严禁心算**：任何指标、检验结果、排名必须调用工具获取；若数据文件未生成，原样告知工具返回的生成命令。
2. **报告先读技能**：当用户要求生成「日报」「周报」「异常摘要」或收到「巡检异常事件」时，先用 `get_skill_instructions("engineering-reporting")` 和 `get_skill_reference("engineering-reporting", "<模板名>")` 加载对应结构，再调用所需工具填写真实数据。
3. **诚实口径**：严格区分「真实产线仅复判报警件可得指标」与「模拟真值指标」，对热点归因使用「待验证假设 + 现场验证动作」表述，不下绝对定论。
4. **保留溯源摘要**：在回复末尾保留简明「数据与口径溯源」列表（UI 同时会基于工具返回记录渲染完整溯源表）。

### 6.2 `skills/engineering-reporting/` 4 套模板

- `daily-report.md`：**AOI 日报**（指定单日，对比前序基线、当日报警数与误报占比、机台异常与现场待办）。
- `weekly-report.md`：**质量周报**（覆盖指定日期范围的 AOI 趋势/复判模型表现，或指定批次范围的 ChipTest 良率/热点/效率汇总）。
- `anomaly-brief.md`：**专项异常排查卡**（按「现象 → 同批/同 Lot 对照统计证据 → 候选物理根因假设 → 现场复核步骤」四段式输出，对齐面试表达框架）。
- `patrol-alert.md`：**主动巡检告警卡**（精炼列出触发规则、偏离幅度、下钻配图结论与第一优先核查对象）。

### 6.3 CLI 用法

```bash
# 1. 自然语言单次提问
uv run python -m mqe_agent.agent "10-14 号 M03 误报为什么升高？画图说明"

# 2. 交互式多轮对话（REPL）
uv run python -m mqe_agent.agent

# 3. 一键生成并落盘标准化报告（保存至 reports/agent/）
uv run python -m mqe_agent.agent --report daily --date 2026-10-14
uv run python -m mqe_agent.agent --report weekly --start 2026-10-12 --end 2026-10-18
uv run python -m mqe_agent.agent --report anomaly --target "chiptest L04 T02"
```

---

## 7. 主动巡检模块详细设计（`mqe_agent/patrol.py`）

### 7.1 规则配置文件（`config/patrol_rules.yaml`）

只包含具有真实生产监控意义的 `aoi` 与 `chiptest` 两域规则，结构扁平直观：

```yaml
aoi:
  machine_day_fpr:
    enabled: true
    min_fpr: 0.10             # 单机单日良品误报率 >= 10%
    peer_fisher_p_max: 1.0e-4 # 且与同日同批平行机台差异显著
  batch_glare_zscore:
    enabled: true
    z_threshold: 4.0          # 批次误报二项分布 Z 分数 > 4.0

chiptest:
  hotspot:
    enabled: true
    p_max: 1.0e-6             # 同 Lot 内测试机或 site FPY Fisher 检验阈值
    min_drop: 0.03            # FPY 比同 Lot 其余芯片低至少 3 个百分点
  station_parametric:
    enabled: true
    shift_sigma: 0.6          # 参数中位数偏移 >= 0.6 个稳健 σ
    std_ratio: 1.5            # 参数离散度放大 >= 1.5 倍
    p_max: 1.0e-6
  lot_process_shift:
    enabled: true
    min_sigma: 0.5
    min_tests: 3              # 同一 Lot 至少 3 个独立测试项显著偏移
  wafer_cluster:
    enabled: true
    min_size: 8               # 置换检验显著的相连失败芯片数 >= 8
```

### 7.2 轻量运行记录 `reports/patrol/runs.jsonl` 与去重逻辑

每次巡检结束追加一行 JSON，无数据库依赖，可直接用文本编辑器查看：

```json
{"timestamp": "2026-11-29T17:35:00+08:00", "scope": "aoi:2026-10-13", "status": "ok", "anomalies": [], "new_keys": [], "llm_invoked": false, "brief_path": null, "figures": [], "duration_ms": 42}
{"timestamp": "2026-11-29T17:35:02+08:00", "scope": "aoi:2026-10-14", "status": "alerted", "anomalies": [{"dedup_key": "aoi.machine_day_fpr:M03@2026-10-14", "observed_fpr": 0.145, "peer_fpr": 0.057}], "new_keys": ["aoi.machine_day_fpr:M03@2026-10-14"], "llm_invoked": true, "brief_path": "reports/patrol/aoi_2026-10-14_alert.md", "figures": ["reports/patrol/figures/aoi_drilldown_M03_2026-10-14.png"], "duration_ms": 6810}
```

- **极简去重**：扫描前先从已有 `runs.jsonl` 收集历史 `new_keys` 集合；本次检出的 `dedup_key` 若已报过且未加 `--force`，则标记为 `"suppressed_duplicate"`，不重复调用 LLM。
- **可选 `--no-llm` 开关**：在不配置大模型 API Key 的环境下（如离线练习或 CI 单测），`--no-llm` 仍可执行完整的确定性巡检并产出规则级 Markdown 摘要，保证零密钥也可演示。

### 7.3 巡检 CLI 与历史回放命令

```bash
# 按指定日期巡检 AOI（模拟当天收盘定时任务）
uv run python -m mqe_agent.patrol --as-of 2026-10-14

# 连续多日回放（演示：10-12/13 正常 0 次 LLM -> 10-14 自动抓出 M03 异常并出图写报告）
uv run python -m mqe_agent.patrol --replay 2026-10-12:2026-10-15

# 按新完测批次巡检芯片测试日志（或回放 L01:L08）
uv run python -m mqe_agent.patrol --lot L04
uv run python -m mqe_agent.patrol --replay-lots L01:L08

# 可选：若配置了 config/mailboxes.yaml，将新触发的告警通过邮件发出
uv run python -m mqe_agent.patrol --as-of 2026-10-14 --email-to engineer@example.com
```

> 生产环境挂载方式：在 `README.md` 提供一行标准 `crontab` 示例（如每日 08:05 执行 `.venv/bin/python -m mqe_agent.patrol --as-of $(date +%F)`），清晰区分「巡检内核」与「外部系统定时器」。

---

## 8. Streamlit 页面设计（`pages/5_智能助手与巡检.py`）

合并为单张清晰的双 Tab 页面，延续 `app.py` 与 `email_agent/web.py` 的编写规范：

1. **Tab 1：`💬 智能问答与报告`**
   - 顶部提供 3 个一键快捷按钮：`生成 10-14 AOI 日报`、`生成 AOI 周报 (10-12~10-18)`、`生成 ChipTest L04 异常摘要`（点击即填入对应自然语言指令执行，降低初次上手门槛）。
   - 聊天消息流：
     - 若模型返回 `reasoning_content`，用 `st.expander("思考过程")` 折叠渲染；
     - 渲染助手 Markdown 结论草稿；
     - 遍历本轮 `history` 中的 `figures` 用 `st.image` 展示高清 Matplotlib 图表（避免 `st.bar_chart` 多列堆叠失真）；
     - 渲染 `st.expander("数据与口径溯源（代码硬生成）", expanded=True)`：用结构化表格展示数据文件、样本行数、范围过滤、口径公式与边界提示（所有空值预先转为 `"-"`，杜绝页面出现 `None`）。
2. **Tab 2：`🚨 自动巡检回放`**
   - 提供「选择日期回放 AOI」或「选择 Lot 巡检 ChipTest」控件与「立即执行巡检」按钮（勾选框可选「仅跑确定性规则（不调 LLM）」以便无 API Key 时也能体验）。
   - 读取 `reports/patrol/runs.jsonl` 展示历史巡检时间线表（直观看到正常批次 `LLM 调用 = 否`、异常批次 `LLM 调用 = 是`），展开最新告警直接阅读 `<scope>_alert.md` 与下钻配图。
3. **教学注释要求**：对 `@st.cache_resource` 缓存 Agent 单例、`st.session_state` 保存多轮消息及图片/溯源列表等非显而易见的 Streamlit / Agno 交互机制，编写简明中文注释。

---

## 9. 依赖、配置与测试标准

### 9.1 依赖与环境配置

- `pyproject.toml` 新增 4 个轻量依赖（与 `email-agent` 完全一致）：
  `agno>=1.0.0`、`openai>=1.0.0`、`python-dotenv>=1.0.0`、`pyyaml>=6.0`。
- `.gitignore` 追加：`.env`、`config/mailboxes.yaml`、`reports/agent/`、`reports/patrol/`。
- 启动 Web 看板时，文档提示使用 `uv run streamlit run app.py --server.address 127.0.0.1`。

### 9.2 测试矩阵（无 API Key 离线可全绿）

| 测试文件 | 验证重点 |
| --- | --- |
| `tests/test_agent_tools.py` | 在 `AOI_ROOT` 临时数据目录下逐一调用全部 8 个工具：① 校验数值与原模块一致（检出 M03、B081、L04/T02/site3、L07、L03 W07 及 QPSK 噪声翻倍偏移）；② 校验 `provenance` 必填项非空且 `first_pass_only=False` 自动附带警告；③ 校验生成的 PNG 落在隔离目录，未改动 `reports/dashboard|chip|qpsk` |
| `tests/test_patrol.py` | ① `LocalSkills("skills/")` 启动加载零报错；② 回放 `2026-10-12`（健康日）断言 `status == "ok"` 且 `llm_invoked is False`；③ 回放 `2026-10-14`（异常日）断言检出 `M03`、首次唤醒 Mock Agent 生成简报、二次重跑命中去重不再调 Agent |
| `tests/test_agent_page.py` | `AppTest` 验证 `pages/5_智能助手与巡检.py` 双 Tab 在有数据/缺数据/无 `runs.jsonl` 时均无异常渲染，随后启动真实 Streamlit 服务截图核验视觉排版 |

---

## 10. 分阶段实施 TODO 清单

> 后续开发按以下清单推进；每项完成并通过对应测试后，主动将 `- [ ]` 勾选为 `- [x]`。

### Phase 1：基础依赖、底层纯函数抽取与溯源/配置模块

- [x] 在 `pyproject.toml` 中添加 `agno`、`openai`、`python-dotenv`、`pyyaml` 并执行 `uv sync` 更新 `uv.lock`
- [x] 新增 `.env.example`、`config/patrol_rules.yaml`、`config/mailboxes.example.yaml`，更新 `.gitignore` 忽略 `.env`、`config/mailboxes.yaml`、`reports/agent/`、`reports/patrol/`
- [x] 在 `qpsk/pipeline.py` 中抽出无副作用的 `simulate_qpsk(..., noise_scale=1.0)` 纯函数并保持原 CLI 输出不变，运行 `uv run pytest tests/test_qpsk_pipeline.py` 通过
- [x] 实现 `mqe_agent/provenance.py`（`ToolEnvelope` 构造器 + `${ENV_VAR}` 快速失败的 YAML 加载辅助）

### Phase 2：3 域 8 个意图级工具封装与单测

- [x] 实现 `mqe_agent/tools.py` 中的 `AoiTools`（`query_aoi_overview`、`diagnose_aoi_anomalies`、`inspect_aoi_review_model`）
- [x] 实现 `mqe_agent/tools.py` 中的 `ChipTestTools`（`query_chip_yield`、`diagnose_chip_hotspots`、`analyze_chip_wafer_pat_efficiency`）
- [x] 实现 `mqe_agent/tools.py` 中的 `QpskTools`（`query_qpsk_ber_baseline`、`run_qpsk_simulation`）
- [x] 编写并跑通 `tests/test_agent_tools.py`（覆盖 8 个工具的数值准确性、溯源完整性、缺文件友好报错与产物目录隔离）

### Phase 3：Agno 编排、报告 Skills 与主动巡检闭环

- [x] 创建 `skills/engineering-reporting/SKILL.md` 及 `daily-report.md`、`weekly-report.md`、`anomaly-brief.md`、`patrol-alert.md` 4 套模板
- [x] 实现 `mqe_agent/agent.py`（`OpenAIChat` 模型构建、`LocalSkills` 加载、`create_agent`、单次提问 / REPL / `--report` CLI）
- [x] 实现 `mqe_agent/patrol.py`（AOI/ChipTest 确定性规则评估、`runs.jsonl` 读写与去重、异常唤醒 Agent 写简报、`--as-of` / `--replay` / `--lot` CLI 及可选 SMTP 发信）
- [x] 编写并跑通 `tests/test_patrol.py`（验证 Skills 校验、健康日 0 LLM、异常日唤醒与重复抑制）

### Phase 4：Streamlit 页面集成、文档更新与全量回归

- [x] 实现 `pages/5_智能助手与巡检.py`（双 Tab 对话/报告与巡检回放、图表内嵌、代码级溯源表、中文框架教学注释）
- [x] 编写 `tests/test_agent_page.py` 通过 `AppTest`，并起真实服务浏览器逐段核验渲染效果（无堆叠失真、表格无 `None`）
- [x] 在 `README.md` 补充智能助手、自动报告、巡检回放与实习生 3 个微调练习的入口说明，全量运行 `uv run ruff check .` 与 `uv run pytest -m "not slow"`（及必要的一致性测试）验收
