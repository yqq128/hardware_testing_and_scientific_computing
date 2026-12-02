# Python 实战速通课｜边做测试数据边学语法

> **这门课怎么学？**
> 不用从头啃几百页 Python 基础教材，也不在 1 对 1 讲业务时现场学语法。
> 这门课只挑本项目真正用到的 Python 写法，拆成 **7 个 15~20 分钟微课**。
> 每课都是：**核心写法 → 10 行最小例子 → 改一个真实测试数据小练习 → 一条命令自检通过**。

---

## 开始前：带教与学员约定（必读）

1. **每次带教前先过一课**：带教前自己花 20~30 分钟把对应那一课的练习文件改完，跑通自检命令：
   ```bash
   uv run python python-practice/check.py 1   # 检查第 1 课（1~7 对应 7 课）
   ```
2. **卡住先独立试 10 分钟**：遇到报错**先读最后一行**（错误类型 + 原因）和倒数几行的**文件名与行号**。可以查资料或问 AI 解释报错，带着“我改了哪、报错最后一行是什么”来复盘，带教只帮你拆真实卡点。
3. **写完自己看对照答案**：自检全绿后，再打开 `python-practice/solutions/` 对比写法差异；**禁止直接复制答案交差**——面试时会被追问“改一行条件结果怎么变”。

---

## 课程总览（直通 AOI / ChipTest / QPSK）

| 课次    | 主题（只学本项目用到的）                        | 对应练习文件                   | 完成后能直接看懂仓库哪部分                        |
| ------- | ----------------------------------------------- | ------------------------------ | ------------------------------------------------- |
| 第 1 课 | 列表、条件、循环、`None` 与安全除法             | `ex01_basics.py`               | AOI 报警阈值判定、分母为 0 保护                   |
| 第 2 课 | 字典 `dict` 分组计数                            | `ex02_dicts.py`                | 按机台 / site 统计首测良率                        |
| 第 3 课 | `Path` 路径与 `csv.DictReader` 读表             | `ex03_csv_and_paths.py`        | [学习计划](学习计划.md) 的 8 行芯片小表与日志读取 |
| 第 4 课 | 函数封装、异常处理与看懂 Traceback              | `ex04_functions_and_errors.py` | `aoi/metrics.py`、`chiptest/yield_analysis.py`    |
| 第 5 课 | NumPy 向量化（告别手写 `for` 循环）             | `ex05_numpy.py`                | `qpsk/pipeline.py`（157 行通信仿真全貌）          |
| 第 6 课 | Pandas 表格 5 招（读表、去重、筛选、`groupby`） | `ex06_pandas.py`               | `aoi/data.py` 与 01–02 号业务 Notebook            |
| 第 7 课 | 类（`class`）与 `@dataclass`                    | `ex07_classes.py`              | `aoi/paths.py`、`aoi/diagnosis.py` 与 `mqe_agent` |

---

## 第 1 课：列表、条件、循环与 `None`

### 1. 先记住这 6 个最常用写法

| 概念     | Python 写法                | 怎么用 / 注意什么                               |
| -------- | -------------------------- | ----------------------------------------------- |
| 变量赋值 | `x = 0.75`                 | 直接赋值，不需要提前声明类型，行末不加分号      |
| 代码块   | 冒号 `:` + **4 空格缩进**  | `if` / `for` / `def` 下面靠缩进区分归属         |
| 列表     | `a = [0.2, 0.8]`           | 装一组数据，常用 `len(a)` 取长度、`a.append(x)` |
| 遍历元素 | `for s in a:`              | 依次取出列表里的每个值赋给 `s`                  |
| 逻辑空值 | `and`、`or`、`not`、`None` | `None` 表示“没有值”；判断空值写 `x is None`     |
| 格式化   | `f"FPR={fpr:.2%}"`         | 字符串前加 `f`，`.2%` 自动乘 100 并带 `%`       |

### 2. 10 行最小例子（先看懂）

```python
scores = [0.20, 0.65, 0.50, 0.12]
alarms = 0

for s in scores:
    if s >= 0.50:
        alarms += 1

rate = alarms / len(scores) if len(scores) > 0 else None
print(f"报警 {alarms} 件，占比 {rate:.1%}")
```

> **质量工程细节**：当分母是 `0` 时不要返回 `0.0`（那会误导成“误报率 0%”），要返回 `None` 或 `nan`（对应 `app.py` 里的 `n/a`）。

### 3. 本课代码练习

打开 [`python-practice/exercises/ex01_basics.py`](../python-practice/exercises/ex01_basics.py)，完成 3 个小函数：

1. `classify_aoi_score(score, threshold=0.5)`：大于等于阈值返回 `"NG"`，否则返回 `"OK"`。
2. `safe_rate(numerator, denominator)`：分母为 `0` 返回 `None`，否则返回 `numerator / denominator`。
3. `summarize_alarms(scores, threshold=0.5)`：返回 `(报警总数, 报警率)` 元组。

运行自检：`uv run python python-practice/check.py 1`

---

## 第 2 课：字典 `dict` 分组统计

### 1. 字典怎么按名称分组计数？

在测试数据分析里，最常做的事是“**按机台 / site / 缺陷类型分组统计**”。字典 `dict` 就像“按名字检索的计数器”，用机台名当键（key）存次数，不用提前知道一共有多少台机台：

```python
counts = {}  # 空字典
machines = ["M01", "M03", "M01", "M03", "M03"]

for m in machines:
    # counts.get(m, 0) 的意思是：如果 m 还没出现过，先当成 0，避免 KeyError！
    counts[m] = counts.get(m, 0) + 1

print(counts)  # {'M01': 2, 'M03': 3}
```

### 2. 常见踩坑

- 直接写 `counts[m] += 1`，当 `m` 第一次出现时会报 **`KeyError`**。正确写法：`counts.get(m, 0) + 1` 或提前判断 `if m not in counts:`。
- 遍历字典键值对用 `for key, val in counts.items():`。

### 3. 本课代码练习

打开 [`python-practice/exercises/ex02_dicts.py`](../python-practice/exercises/ex02_dicts.py)，完成 2 个函数：

1. `count_by_machine(records)`：输入多条只含 `(machine_id, is_alarm)` 的记录，统计每台机台报警了几次。
2. `fpy_by_site(records)`：输入 `(site, passed)` 列表，用字典汇总每个 `site` 的首测良率 `{"1": 0.5, "2": 0.666...}`。

运行自检：`uv run python python-practice/check.py 2`

---

## 第 3 课：`Path` 路径与 `csv.DictReader` 读表

### 1. 为什么用 `Path` 和 `with open`？

- **别手拼字符串路径**：Windows 用 `\`，macOS/Linux 用 `/`。用标准库 `pathlib.Path`，路径拼接统一写 `folder / "chip_practice.csv"`。
- **用 `with open(...) as f:`**：代码块结束时会自动关闭文件，不会因为中途出错而忘记释放。
- **用 `csv.DictReader(f)`**：自动把 CSV 第一行表头变成字典的键，读出来的每一行都是 `{"part_id": "0001", "site": "1", ...}`（**注意：读出来的字段全都是字符串 `str`，算数值前要 `int()` 或 `float()`**）。

### 2. 10 行最小例子

```python
import csv
from pathlib import Path

csv_path = Path("python-practice/data/chip_practice.csv")
with csv_path.open("r", encoding="utf-8", newline="") as f:
    for row in csv.DictReader(f):
        if row["pass_no"] == "1":
            print(row["part_id"], row["site"], row["result"])
```

### 3. 本课代码练习

打开 [`python-practice/exercises/ex03_csv_and_paths.py`](../python-practice/exercises/ex03_csv_and_paths.py)，直接读取仓库内置的 [`chip_practice.csv`](../python-practice/data/chip_practice.csv)（与[四周学习计划](学习计划.md#第一项练习从-csv-算出首测良率)完全一致）：

1. 统计无效行数量（`result` 不是 `"P"` 也不是 `"F"` 的行，如 `?`）。
2. 按 `site` 计算**首测良率（FPY）**（只算 `pass_no == "1"` 且结果有效的芯片）。
3. 计算**复测后最终良率（Final Yield）**（以有效首测芯片为固定分母，每颗取最后一次有效结果）。

先自己心算对照：site 1 为 `1/2`，site 2 为 `2/3`，总体首测 `3/5`（60%），无效行 `1`，复测后 `4/5`（80%）。

运行自检：`uv run python python-practice/check.py 3`

---

## 第 4 课：函数封装、异常处理与看懂 Traceback

### 1. 读懂报错只看两处（最重要技能！）

Python 报错会打印一长串（Traceback），新手最容易被吓住。其实**从下往上读**：

1. **最后一行**：告诉你错在什么类型、为什么错（比如 `ValueError: invalid literal for int() with base 10: 'abc'`）。
2. **倒数第二行（或你自己文件名那一行）**：告诉你哪一文件第几行触发的。

### 2. 防御性解析（对应 `chiptest/logparse.py` 的脏数据体检）

真实测试日志里常有 `"nan"`、`"1E+38"` 哨兵值或坏掉的文本，不能一遇到脏行就让整批解析崩掉：

```python
def parse_float_or_none(raw: str) -> float | None:
    text = raw.strip()
    if not text or text.lower() == "nan":
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return None if value >= 1e37 else value
```

### 3. 本课代码练习

打开 [`python-practice/exercises/ex04_functions_and_errors.py`](../python-practice/exercises/ex04_functions_and_errors.py)：

1. 实现 `parse_measurement(text)`：能把正常数字转为 `float`，遇到空字符串、`"nan"`、无法解析的字符串（如 `"ERR"`）或 `>= 1e37` 的哨兵值时安全返回 `None`。
2. 实现 `summarize_measurements(raw_values)`：统计有效值数量、脏数据数量、均值（无有效值时均值为 `None`）。

运行自检：`uv run python python-practice/check.py 4`

---

## 第 5 课：NumPy 向量化（直接看懂 `qpsk/pipeline.py`）

### 1. 为什么不用 `for` 循环算 40 万个比特？

在 Python 里用原生 `for` 循环逐个对比几十万个比特会比较慢；科学计算一般用 **`numpy.ndarray`**——把一整批数据当成一个整体做加减乘除和比较（底层直接跑高效数值运算）：

```python
import numpy as np

tx = np.array([0, 1, 1, 0])
rx = np.array([0, 1, 0, 0])

errors = np.count_nonzero(tx != rx)   # 一次比较整组数组，不用写 for！
ber = errors / len(tx)                # 0.25
```

### 2. 布尔掩码（Boolean Mask）筛选

```python
eb_n0 = np.array([0, 4, 8, 12])
ber = np.array([0.078, 0.012, 0.00014, 0.0])

# 只挑出“没发生误码”的信噪比点
zero_error_snrs = eb_n0[ber == 0.0]   # array([12])
```

### 3. 本课代码练习

打开 [`python-practice/exercises/ex05_numpy.py`](../python-practice/exercises/ex05_numpy.py)，不准写 `for` 循环，纯用 NumPy 向量化完成：

1. `count_bit_errors(tx_bits, rx_bits)`：统计错误比特数与 BER。
2. `qpsk_hard_decision(symbols)`：复数数组 `symbols` 按实部/虚部是否 `< 0` 硬判决还原为比特序列（直接对应 [`qpsk/pipeline.py`](../qpsk/pipeline.py#L24-L25) 的核心一行！）。
3. `zero_error_upper_95(total_bits)`：计算零误码时的单侧 95% 置信上限（`-np.expm1(np.log(0.05) / total_bits)`）。

运行自检：`uv run python python-practice/check.py 5`

---

## 第 6 课：Pandas 表格核心 5 招（直通 `aoi` / `chiptest`）

### 1. 只记这 5 个高频动作就够看懂全仓数据分析代码

| 动作               | 写法                                                       | 本项目对应场景                                                     |
| ------------------ | ---------------------------------------------------------- | ------------------------------------------------------------------ |
| 1. 读 CSV          | `df = pd.read_csv(path)`                                   | 加载检测明细                                                       |
| 2. 去重与排序      | `df.drop_duplicates("inspection_id")`                      | 清除整行脏重复（**注意不能按 `product_id` 去重，会误删合法复测**） |
| 3. 取首检 / 派生列 | `df["seq"] = df.groupby("product_id").cumcount() + 1`      | 只统计每件产品的首检                                               |
| 4. 条件过滤        | `verified = df[df["reference_result"].isin(["OK", "NG"])]` | 排除无人工复判的记录                                               |
| 5. 分组聚合        | `df.groupby("machine_id").agg(...)`                        | 按设备算出报警数、误报数与误报占比                                 |

### 2. 本课代码练习

打开 [`python-practice/exercises/ex06_pandas.py`](../python-practice/exercises/ex06_pandas.py)，读取内置 12 行模拟数据 [`aoi_mini.csv`](../python-practice/data/aoi_mini.csv)（刻意埋了 1 条重复 `inspection_id`、2 条同工件复测、1 条缺失 `reference_result`）：

1. 按 `inspection_id` 去重，并标记每个 `product_id` 的首检（`is_first_pass`）。
2. 在“首检且有 `reference_result`”的口径下，按 `machine_id` 汇总检测数、报警数、误报数（`aoi_result == "NG"` 且 `reference_result == "OK"`）和误报占比。

运行自检：`uv run python python-practice/check.py 6`

---

## 第 7 课：类（`class`）与 `@dataclass`

### 1. 为什么需要 `class`？看懂两个最常见的关键字

前 6 课里，数据放在字典或列表里，计算函数放在外面。当我们要同时跟踪多台设备、或者把一份诊断报告里的十几个字段打包传给别人时，用 `class`（类）最清楚——**类就像一张蓝图，把“数据”和“专门操作这份数据的函数”绑在一起**。

你只需要先分清以下两个词：

- **`__init__`**：每次用蓝图造一个新对象（例如 `m03 = MachineCounter("M03")`）时自动跑一次的初始化函数，用来设初始属性。
- **`self`**：指“**当前这一个对象自己**”。`m01` 和 `m03` 都是用同一个类造出来的，但 `m01.alarms` 和 `m03.alarms` 存在各自的 `self` 里，互不串台。

```python
class MachineCounter:
    def __init__(self, machine_id: str) -> None:
        self.machine_id = machine_id
        self.alarms = 0

    def add_alarm(self) -> None:
        self.alarms += 1

m01 = MachineCounter("M01")
m03 = MachineCounter("M03")
m03.add_alarm()
print(m01.alarms, m03.alarms)  # 0 1（两台设备各自计数，互不影响）
```

### 2. 本项目出镜率极高的 `@dataclass`

如果一个类主要用来**打包一组相关数据**（比如路径配置 `aoi/paths.py` 里的 `Paths`、诊断报告 `aoi/diagnosis.py` 里的 `DiagnosisReport`、工具返回包 `mqe_agent/provenance.py` 里的 `ToolEnvelope`），在类上面加一行 `@dataclass`，Python 就会自动帮你生成 `__init__`：

```python
from dataclasses import dataclass

@dataclass(frozen=True)  # frozen=True 表示只读：创建后不能随便改动里面的值
class AoiThresholdRule:
    machine_id: str
    max_fp_share: float = 0.5
```

### 3. 本课代码练习

打开 [`python-practice/exercises/ex07_classes.py`](../python-practice/exercises/ex07_classes.py)，完成两部分：

1. 普通类 `MachineCounter`：实现 `__init__`、`record(aoi_result, reference_result)`（忽略无参考判定的行，累计有效检测/报警/误报）以及 `fp_share_of_alarms()`（0 报警返回 `None`）。
2. 数据类 `AoiThresholdRule`：实现 `is_triggered(counter)`，判断传入设备的误报占比是否超过规则上限。

运行自检：`uv run python python-practice/check.py 7`

---

## 全部 7 课通过之后去哪？

运行一次总自检确认全部过关：

```bash
uv run python python-practice/check.py
```

过关之后，你已经具备看懂仓库主体代码的全部 Python 基础，直接回到 [`docs/学习计划.md`](学习计划.md) 继续第 2 周的 `chiptest` 良率归因或第 3 周的 `qpsk` 仿真即可。
