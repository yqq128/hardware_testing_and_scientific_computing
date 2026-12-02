"""第 1 课练习：列表、条件、循环、None 与安全除法。

运行本文件看输出：
    uv run python python-practice/exercises/ex01_basics.py

运行本课自动自检：
    uv run python python-practice/check.py 1
"""


def classify_aoi_score(score: float, threshold: float = 0.5) -> str:
    """根据缺陷分数判定 AOI 结果：大于等于 threshold 返回 'NG'，否则返回 'OK'。

    提示：用 if ... else ... 分别返回 "NG" 或 "OK"。
    """
    # TODO: 删掉下面的 raise，改成你的条件判断逻辑
    raise NotImplementedError("请完成 classify_aoi_score")


def safe_rate(numerator: float, denominator: float) -> float | None:
    """带零除保护的比例计算：分母为 0 时返回 None，否则返回 numerator / denominator。

    提示：质量工程里分母为 0 不能返回 0.0，否则会被误读成 0% 误报率。
    """
    # TODO: 删掉下面的 raise，处理 denominator == 0 的情况
    raise NotImplementedError("请完成 safe_rate")


def summarize_alarms(scores: list[float], threshold: float = 0.5) -> tuple[int, float | None]:
    """统计一组 AOI 分数中的报警总数与报警占比。

    提示：用 for 循环遍历 scores，调用上面的 classify_aoi_score 和 safe_rate。
    返回值是二元组 (alarm_count, alarm_rate)。
    """
    # TODO: 删掉下面的 raise，补全循环计数与比例计算
    raise NotImplementedError("请完成 summarize_alarms")


if __name__ == "__main__":
    sample_scores = [0.12, 0.50, 0.78, 0.31]
    print("第 1 课自测输出：", summarize_alarms(sample_scores))
