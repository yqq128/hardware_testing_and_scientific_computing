# ADR：质量工程与通信实验 Agent 编排与主动巡检架构决策

- **状态**：Accepted（已按实习项目定位精简定稿）
- **日期**：2026-11-29
- **适用范围**：`apple-mqe-interview`（覆盖 `aoi`、`chiptest`、`qpsk` 三个练习方向）
- **关联文档**：工程实现规范与 TODO 清单见 [`docs/rfc-agent-orchestration-and-patrol.md`](rfc-agent-orchestration-and-patrol.md)

---

## 背景与项目定位约束

当前仓库包含三套面向硬件测试与通信方向的模拟实验与代码基线（`aoi/`、`chiptest/`、`qpsk/`）以及多页 Streamlit 看板（`app.py` + `pages/1..4`）。在此基础上新增两项 Agent 能力：

1. **交互式编排与报告自动化**：工程师自然语言提问 → Agent 解析意图 → 调用确定性分析工具 → 输出**图表 + 结论草稿**，并强制附带**溯源信息**；优先把日报、周报、异常摘要自动化。
2. **主动巡检 Agent（「问题找人」）**：按周期/批次扫描核心质量指标，异常先于人来报，把被动翻看板变成主动推送异常线索。

### 首要约束：面向大学生实习与面试讲解

结合 [`docs/项目评估与调整.md`](项目评估与调整.md) 与 [`docs/学习计划.md`](学习计划.md)，本项目本质上是**大学生实习与求职陪练项目**，而非 7×24 在线多租户 SaaS。架构设计必须同时满足三条硬标准：

- **读得懂、改得动**：总新增代码控制在 **5 个扁平 Python 文件、约 800–1,000 行**（对齐 `/Users/Phil/Workspace/Study/AI/email-agent` 的 4 文件极简体量），不引入重型状态库、多层抽象子包或后台常驻守护进程；实习生半小时能通读全链路，并能独立改一条规则或模板完成验证。
- **物理与工程逻辑自洽**：严格区分「带生产时序/批次的质检数据（AOI、ChipTest）」与「固定种子的通信链路数值仿真（QPSK）」，不做违背工程常识的硬凑设计。
- **经得起面试深挖**：能用代码机制正面回答「为什么加 Agent」「怎么防止大模型胡编良率数字与统计口径」「模拟巡检与真实产线上线的边界在哪里」。

---

## ADR-01：编排底座 —— 1:1 借鉴 `email-agent` 的极简 Agno 模式

### 决策

直接复用 `/Users/Phil/Workspace/Study/AI/email-agent` 已实测跑通的 **Agno `Agent` + 内聚 `Toolkit` + `LocalSkills` 渐进式技能 + `OpenAIChat`** 方案，并保持同构的扁平文件布局（CLI + Streamlit 共享同一个 `create_agent()` 工厂）。

### 从 `email-agent` 直接复用的实践与取舍

| 能力点 | `email-agent` 原有做法 | 本项目的采用与裁剪 |
| --- | --- | --- |
| 模型与协议层 | `OpenAIChat(id=..., api_key=..., base_url=...)` + 入口首行 `load_dotenv()` | **原样复用**（注意参数名为 `id=` 而非 `model=`，兼容智谱 GLM / DeepSeek / OpenAI 等任意端点） |
| 思考过程展示 | 使用模型原生 `reasoning_content`，**不开 `reasoning=True`** | **原样复用**（避免第三方端点上手动 `think` 工具 JSON 解析报错；UI 用 `st.expander("思考过程")` 折叠展示） |
| 工具状态共享 | `EmailAssistantTools` 用实例属性 `self._store` 保存已读邮件元数据，零跨模块全局变量 | **原样复用**：工具集用实例属性 `self.history` 记录本轮调用产生的图表路径与溯源字典，顶层直接读取，不造复杂的 `RunContext` 侧通道类 |
| 模板按需加载 | `Skills(loaders=[LocalSkills("skills/")])` 挂载 7 套邮件 HTML 模板 | **原样复用**：建立 `skills/engineering-reporting/`，按需加载日报 / 周报 / 异常摘要 / 巡检简报 4 套 Markdown 模板，不挤占常驻上下文 |
| YAML 配置校验 | `${ENV_VAR}` 正则展开、缺失即报错、`str()` 防数字别名变 `int`、`frozen=True` dataclass | **原样复用**：用于 `config/patrol_rules.yaml` 与可选邮箱配置 |
| HITL 暂停表单 | `UserControlFlowTools` + `InMemoryDb` + `st.form`（防缺参误发外部邮件） | **按需裁剪**：本项目查数、画图、小样本仿真均为**本地只读秒级操作**，缺时间范围时采用默认全量并在溯源中标明，**去掉本地查询的 HITL 暂停表单**以简化一半 UI 状态代码；仅在启用可选真实发信时保留确认 |
| Web 交互页 | `@st.cache_resource` 单例缓存 Agent + `--server.address 127.0.0.1` | **原样复用**，合并为单张双 Tab 页面 `pages/5_智能助手与巡检.py`，并像 `app.py` 一样补充面向初学者的框架语义中文注释 |

---

## ADR-02：防幻觉铁律 —— 确定性计算与 LLM 解耦 + 代码层硬生成溯源

### 决策

1. **零 LLM 心算铁律**：所有质量与通信指标（FPR、Recall、Precision、Fisher 精确检验 `p` 值、批次 Z-score、FPY、复测恢复率、稳健 σ / Cpk、残差 PAT、晶圆空间置换检验、QPSK 误码率与零错误 95% 单侧上限）以及全部 Matplotlib 图表，**100% 调用仓库现有的 `aoi/`、`chiptest/`、`qpsk/` Python 函数计算生成**。LLM 仅负责理解提问、选择工具、串联多步证据并起草文字结论。
2. **代码层硬生成溯源信封（`ToolEnvelope`）**：每个工具在完成 DataFrame 切片和计算后，由 Python 代码直接构造 `provenance` 字典（严禁靠 Prompt 让大模型凭记忆手写表名和口径），并由 CLI / Streamlit 从工具执行记录中**确定性渲染「数据溯源卡片」与图表**，即使模型总结时漏写某句话，界面上的溯源表与图片依然完整准确。
3. **分域溯源语义对齐（不硬套同一套字段）**：
   - **生产质检与测试域（`aoi`、`chiptest`）**：溯源输出「数据表路径与样本行数 + 统计口径与分母（如 `is_first_pass=True`）+ **实际时间范围或 Lot/测试机范围** + 仅模拟数据可得字段标记 + 方法论边界」。
   - **通信链路仿真域（`qpsk`）**：仿真数据无生产时间戳，溯源输出「数据文件/仿真入口 + **实验参数口径（每点比特数、随机种子、$E_b/N_0$ 范围、噪声缩放系数、理想相干 Gray QPSK + AWGN 假设）** + 零误码置信上限说明」。

---

## ADR-03：工具粒度拆分 —— 「分析意图级」3 域 8 工具方案

### 决策

将 `aoi`、`chiptest`、`qpsk` 按**工程师的一次完整分析提问意图**拆分为 3 个 Agno `Toolkit`、共 **8 个工具**（AOI 3 个 + ChipTest 3 个 + QPSK 2 个）。

### 粒度取舍依据

- **拒绝过粗（每个方向只包 1 个 `run_pipeline` 工具）**：问一句“10-14 号 M03 怎么了”也会重跑数据清洗 + 训练随机森林 + 重画全部 9 张图（耗时 >10 秒），且无法传日期/机台/Lot 做局部切片，还会覆盖 `reports/` 下的默认图片。
- **拒绝过细（把 40+ 个底层函数 1:1 暴露给 Agent）**：DataFrame 无法通过 JSON 参数在工具间传递；更重要的是，若让 LLM 自己拼 `load_clean → first_pass → with_reference → rollup`，一旦漏调 `first_pass` 就会把复测样本混入分母，造成**静默统计口径错误**。
- **拒绝凑数工具**：第 1 天的混淆矩阵纯公式练习已有独立交互页 `pages/1_指标计算器.py`，不塞进 Agent 工具集干扰路由。

### 3 域 8 工具矩阵

| Toolkit | 工具名称 | 解决的工程问题 | 复用的现有模块 |
| --- | --- | --- | --- |
| `AoiTools` | `query_aoi_overview` | 指定日期范围/产线/设备/班次的检测量、报警趋势、各机台误报与缺陷分布（日报/周报核心入口） | `aoi.data`, `aoi.metrics`, `aoi.plots` |
| `AoiTools` | `diagnose_aoi_anomalies` | 误报突增排查：设备×日期热力图、单机单日三维对照（Fisher 精确检验 + 3h 亮度衰减）、跨机台反光批次 Z-score 筛查、夜班卡方检验 | `aoi.diagnosis`, `aoi.plots` |
| `AoiTools` | `inspect_aoi_review_model` | 复判模型验证集基线对比、Recall≥98% 阈值选择、留出测试集复判减负率与 95% 置信区间、端到端保留率及反光批次漂移表现 | `aoi.review_model`, `aoi.plots` |
| `ChipTestTools` | `query_chip_yield` | 指定 Lot/测试机的首测良率 FPY、复测后最终良率、复测恢复率及首测失败硬 Bin Pareto | `chiptest.yield_analysis`, `chiptest.plots` |
| `ChipTestTools` | `diagnose_chip_hotspots` | 低良率归因：同 Lot 对照定位测试机/site 热点、复测恢复指纹与待验证硬件假设、参数偏移/电源噪声检验、整批工艺偏移识别 | `chiptest.attribution`, `chiptest.parametric`, `chiptest.plots` |
| `ChipTestTools` | `analyze_chip_wafer_pat_efficiency` | 按 `section` 查看晶圆空间划伤置换检验与径向边缘损失、稳健 Cpk 与残差 PAT 离群筛选、测试耗时占比与贪心顺序优化/删项 What-If | `chiptest.wafer`, `chiptest.parametric`, `chiptest.efficiency`, `chiptest.evaluation`, `chiptest.plots` |
| `QpskTools` | `query_qpsk_ber_baseline` | 读取默认 QPSK BER 结果，对照理论曲线，解释高信噪比零误码 95% 单侧上限与稀有误码采样波动 | `reports/qpsk/qpsk_ber.csv`, `qpsk.pipeline.theoretical_ber` |
| `QpskTools` | `run_qpsk_simulation` | 自定义每点比特数、随机种子或噪声功率缩放系数（如验证噪声翻倍曲线右移 3 dB），输出独立 BER 曲线与星座图 | `qpsk.pipeline` |

> **产物隔离约定**：工具生成的图片统一写入 `reports/agent/<run_id>/`（巡检写入 `reports/patrol/figures/`），**绝不覆盖** `reports/dashboard/`、`reports/chip/`、`reports/qpsk/` 下的 Notebook 对照基线文件，确保既有 `pytest` 一致性测试零受影响。

---

## ADR-04：主动巡检设计 —— 仅覆盖时序/批次域，「规则先行 + 按天/按批回放 + JSONL 落盘」

### 决策

1. **巡检范围聚焦 `aoi` 与 `chiptest`（排除 `qpsk`）**：
   - `aoi` 具有自然日与班次时间戳，按**日期窗口**巡检单机误报率突增与批次反光异常；
   - `chiptest` 具有生产批次序列（`L01`–`L08`），按**新完测 Lot** 巡检 site/测试机良率热点、参数噪声/偏移、整批工艺偏移与晶圆划伤集群；
   - `qpsk` 为静态参数仿真，无生产巡检物理意义，不纳入巡检规则。
2. **两阶段巡检漏斗（Rule-First, LLM-On-Anomaly）**：
   - **阶段 1（纯 Python 确定性扫描，零 LLM）**：读取 `config/patrol_rules.yaml` 阈值，直接调用 `aoi` / `chiptest` 统计函数检查目标日期或 Lot。若无异常（或该 `rule_id:entity` 已在历史记录中报过且未加 `--force`），直接追加一行 `status="ok", llm_invoked=false` 心跳并退出——**零 Token 消耗、零告警抖动**。
   - **阶段 2（仅新异常唤醒 Agent）**：发现新异常时，调用同一个 Agno Agent 自动执行下钻工具生成配图，套用 `patrol-alert.md` 技能模板产出结构化异常通报 `reports/patrol/<scope>_alert.md`（可选通过复用自 `email-agent` 的轻量 SMTP 函数发出告警邮件）。
3. **轻量化文件存储与历史回放模式（不建 SQLite 状态库）**：
   - 不引入多表 SQLite、UUIDv7 和复杂的工单 ACK 状态机；所有运行记录追加写入肉眼可读的 `reports/patrol/runs.jsonl`；
   - 提供专为静态模拟数据设计的**回放参数**（`--as-of 2026-10-14`、`--replay 2026-10-12:2026-10-15`、`--lot L04`），让实习生在笔记本电脑上就能现场演示「正常日静默跳过 → 异常日自动抓出 M03 光源衰减并生成图文简报」的完整闭环。

---

## ADR-05：实习生实操练习设计与面试诚实表达指南

为与仓库内其他三份 ADR 保持一致的教学闭环，本特性落地后配套以下实操验收与面试表达规范：

### 1. 实习生可亲手完成的 3 个微调练习（每次约 30–45 分钟）

1. **改阈值看检出边界**：打开 `config/patrol_rules.yaml`，把 `aoi.machine_day_fpr.min_fpr` 从 `0.10` 分别改为 `0.06` 和 `0.20`，先手算预测 `--replay 2026-10-12:2026-10-15` 中哪几天会触发 `llm_invoked=true`，再运行命令核对 `runs.jsonl`。
2. **改技能模板控报告结构**：不改任何 Python 代码，在 `skills/engineering-reporting/references/daily-report.md` 中新增「夜班与白班误报对比」章节要求，重跑一次日报命令观察 Agent 输出变化，理解渐进式 Skills 的扩展方式。
3. **验口径防呆机制**：对比 `query_aoi_overview(first_pass_only=True)` 与 `first_pass_only=False` 返回的 `alarms` 数量和 `provenance.caveats` 警告文本，补写一条单元测试断言复测放大提示必然出现。

### 2. 面试高频追问的诚实回答口径

| 面试官典型追问 | 推荐诚实回答要点 |
| --- | --- |
| **“既然已经有 Python 脚本和看板了，为什么还要加一层 Agent？”** | 固定看板适合看预设好的全局图表；但日常写日报/周报或临时排查“为什么周三下午报警变多”时，往往需要跨多个维度先后拉数据、做显著性检验再整理成文字草稿。Agent 负责把自然语言需求路由到已有分析模块并自动汇总初稿，省去手工拼表贴图的时间。 |
| **“质量分析最忌讳数据算错，你怎么防止大模型瞎编良率和口径？”** | 三层保障：① **LLM 不碰算术**，所有指标和检验 `p` 值 100% 由原先有 `pytest` 覆盖的 Python 函数算出；② **口径默认锁死在工具内部**（默认只算 `is_first_pass` 首检），不让模型自己拼 Pandas 过滤条件；③ **溯源由代码生成而非模型口述**，表名、样本量、时间/Lot 范围和图片路径直接由工具返回结构提取并展示在界面上。 |
| **“这个巡检系统上过真实工厂产线吗？如果真上线还差什么？”** | 如实说明：**没有上真实产线**，是在本地模拟的 AOI 与仿 STDF 芯片日志上用 `--replay` 按日期/批次切片回放验证的。核心验证了「确定性规则守门（无异常 0 Token）+ 异常时唤醒 Agent 自动下钻」的两阶段架构。如果接真实产线，还需要把 CSV 读取换成 MES/数仓增量查询，并补上数据库级的告警冷却窗口、值班人 ACK 状态流转和企业 IM/邮件通道。 |
