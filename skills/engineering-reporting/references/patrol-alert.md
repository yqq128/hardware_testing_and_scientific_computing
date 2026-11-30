# 主动巡检告警卡模板

适用：消息以"巡检异常事件"开头，里面是规则引擎已经判定的**新异常**（含规则名、对象、关键数值）。
规则判定本身已经由代码完成，**不要重新判断是否异常**，你的任务是下钻出图并写一张精炼的告警卡。

## 取数

对每个异常事件调用对应的下钻工具，参数直接取自事件里的对象：

| 事件规则 | 下钻调用 |
| --- | --- |
| `aoi.machine_day_fpr` | `diagnose_aoi_anomalies(machine_id=<机台>, day=<日期>)` |
| `aoi.batch_glare_zscore` | `diagnose_aoi_anomalies(start_date=<日期>, end_date=<日期>)` |
| `chiptest.hotspot`、`chiptest.station_parametric` | `diagnose_chip_hotspots(lot_ids=[<Lot>])` |
| `chiptest.lot_process_shift` | `diagnose_chip_hotspots(lot_ids=[<Lot>])` |
| `chiptest.wafer_cluster` | `analyze_chip_wafer_pat_efficiency(section="wafer", lot_id=<Lot>, wafer_id=<晶圆>)` |

多个事件只调用必要的工具，同一个工具能覆盖的不要重复调。

## 结构（全文控制在 300 字以内）

### 🚨 告警：<范围>
- **触发规则**：规则名 + 一句话阈值（取自事件，不要改写数字）。
- **偏离幅度**：异常对象 vs 对照的两个数（取自工具返回值）。
- **下钻结论**：1~2 句，指向图里最关键的现象（写"见图：<图标题>"）。
- **第一优先核查对象**：一个具体的机台 / 测试机 / site / 批次 + 一个现场验证动作（假设口吻）。

不写背景介绍，不写免责声明，不写数据溯源（系统会在文末自动附上代码生成的溯源表）。
