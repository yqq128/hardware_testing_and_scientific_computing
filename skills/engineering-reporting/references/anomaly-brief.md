# 专项异常排查卡模板

适用：针对**一个具体现象**的排查，例如"10-14 号 M03 误报为什么升高"、"chiptest L04 T02 良率低"。
结构刻意固定为四段，对应面试里的表达框架：现象 → 对照证据 → 候选根因 → 现场复核。

## 取数

- AOI 现象：`diagnose_aoi_anomalies(machine_id=<机台>, day=<日期>)`；
  需要量级背景时再加 `query_aoi_overview(start_date=<日期>, end_date=<日期>, machine_ids=[<机台>])`。
- ChipTest 现象：`diagnose_chip_hotspots(lot_ids=[<Lot>])`；
  需要良率背景时加 `query_chip_yield(lot_ids=[<Lot>], stations=[<测试机>])`；
  晶圆图形问题加 `analyze_chip_wafer_pat_efficiency(section="wafer", lot_id=<Lot>)`。
- QPSK 现象：`query_qpsk_ber_baseline()`，要验证猜想时用 `run_qpsk_simulation(...)` 改参数对比。

## 结构

### 1. 现象
一句话，带量化：谁、什么时候、指标从多少变到多少。

### 2. 对照证据
至少给两组对照，每组写两个数和检验结果：
- 同批 / 同 Lot 对照：异常对象 vs 同日同批其他机台（或同 Lot 其余芯片）。
- 自身历史对照：异常对象在其他日期 / 其他 Lot 的表现。
- 有检验结果就写（Fisher p、卡方 p、置换检验 p），没有就不写。

### 3. 候选根因（待验证假设）
按可能性排序，最多 3 条，每条写：假设 → 支持它的证据 → 反驳它的证据（如有）。
工具给出的"待验证假设"可直接引用，但不要升级成结论。

### 4. 现场复核步骤
每条假设对应一个可执行的验证动作和判据，例如：
"测光源照度，低于标称 X% 则成立；换光源后同批复测 FPR 应回到基线。"
最后一行写"第一优先核查对象"。

### 数据与口径溯源
数据文件、行数、范围、口径、模拟数据提示。
