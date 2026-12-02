"""第 1 课参考答案：列表、条件、循环、None 与安全除法。"""


def classify_aoi_score(score: float, threshold: float = 0.5) -> str:
    """根据缺陷分数判定 AOI 结果：大于等于 threshold 返回 'NG'，否则返回 'OK'。"""
    return "NG" if score >= threshold else "OK"


def safe_rate(numerator: float, denominator: float) -> float | None:
    """带零除保护的比例计算：分母为 0 时返回 None。"""
    if denominator == 0:
        return None
    return numerator / denominator


def summarize_alarms(scores: list[float], threshold: float = 0.5) -> tuple[int, float | None]:
    """统计一组 AOI 分数中的报警总数与报警占比。"""
    alarms = 0
    for score in scores:
        if classify_aoi_score(score, threshold) == "NG":
            alarms += 1
    return alarms, safe_rate(alarms, len(scores))
