import pytest

from src.evaluation.metrics.performance import LatencySummary, summarize_latency


def test_summarize_latency_reports_average_and_percentiles():
    summary = summarize_latency([100.0, 200.0, 300.0, 400.0])

    assert summary == LatencySummary(
        average_ms=250.0,
        p50_ms=250.0,
        p95_ms=400.0,
    )


def test_summarize_latency_requires_at_least_one_value():
    with pytest.raises(ValueError, match="至少需要一个延迟值"):
        summarize_latency([])
