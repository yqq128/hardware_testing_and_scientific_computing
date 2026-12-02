# Python 基础实战练习（边做项目边学）

配套讲义请先读 [`docs/python-基础教程.md`](../docs/python-基础教程.md)。

## 目录说明

- `data/`：练习用的小型 CSV（`chip_practice.csv` 8 行、`aoi_mini.csv` 12 行），已经准备好，不用手动新建。
- `exercises/`：`ex01` ~ `ex07` 共 7 课练习模板。**你只需要修改这个目录里的 `# TODO` 部分**。
- `solutions/`：参考实现，自检通过后再对照阅读。
- `check.py`：一键自检脚本，会用中文告诉你哪里没过、输入是什么、期望是什么。

## 常用命令（在仓库根目录运行）

```bash
# 1. 运行单课练习看自己的 print 输出
uv run python python-practice/exercises/ex01_basics.py

# 2. 运行单课自动自检（1 到 7）
uv run python python-practice/check.py 1

# 3. 运行全部 7 课总自检
uv run python python-practice/check.py
```
