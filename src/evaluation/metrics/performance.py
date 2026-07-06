from __future__ import annotations

from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """一组请求延迟的核心汇总指标。"""

    average_ms: float
    p50_ms: float
    p95_ms: float


def summarize_latency(values_ms: list[float]) -> LatencySummary:
    """计算平均、P50 和 P95 延迟。

    当前评估报告里只使用平均值；这个模块为后续生产评估保留 P50/P95 口径。
    """

    if not values_ms:
        raise ValueError("至少需要一个延迟值才能计算性能指标。")

    sorted_values = sorted(values_ms)
    return LatencySummary(
        average_ms=sum(sorted_values) / len(sorted_values),
        p50_ms=median(sorted_values),
        p95_ms=_percentile(sorted_values, 0.95),
    )


def _percentile(sorted_values: list[float], percentile: float) -> float:
    # 生产监控里 P95/P99 通常采用 nearest-rank 口径，含义是“至少有 p 比例的
    # 请求不超过这个值”。小样本评估时这比插值更容易解释。
    rank = max(1, int(len(sorted_values) * percentile + 0.999999))
    return sorted_values[min(rank, len(sorted_values)) - 1]
