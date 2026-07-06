import pytest


def test_calculate_case_metrics_uses_first_relevant_rank():
    from src.evaluation.metrics.aggregate import calculate_case_metrics

    metrics = calculate_case_metrics(
        context_relevance=[False, True, True, False],
        evidence_coverage=[True, False, True],
        key_point_coverage=[True, False, True],
    )

    assert metrics.hit_at_k == 1.0
    assert metrics.mrr_at_k == 0.5
    assert metrics.context_precision == 0.5
    assert metrics.context_recall == pytest.approx(2 / 3)
    assert metrics.average_precision_at_k == pytest.approx(7 / 12)
    assert 0 < metrics.ndcg_at_k < 1
    assert metrics.key_point_recall == pytest.approx(2 / 3)


def test_calculate_case_metrics_handles_no_relevant_context():
    from src.evaluation.metrics.aggregate import calculate_case_metrics

    metrics = calculate_case_metrics(
        context_relevance=[False, False],
        evidence_coverage=[False, False],
        key_point_coverage=[False, False],
    )

    assert metrics.hit_at_k == 0.0
    assert metrics.mrr_at_k == 0.0
    assert metrics.context_precision == 0.0
    assert metrics.context_recall == 0.0
    assert metrics.average_precision_at_k == 0.0
    assert metrics.ndcg_at_k == 0.0
    assert metrics.key_point_recall == 0.0


def test_average_metrics_aggregates_case_and_judge_scores():
    from src.evaluation.metrics.aggregate import CaseScores, average_scores

    summary = average_scores(
        [
            CaseScores(
                hit_at_k=1.0,
                mrr_at_k=1.0,
                context_precision=0.5,
                context_recall=1.0,
                average_precision_at_k=1.0,
                ndcg_at_k=1.0,
                key_point_recall=0.8,
                answer_similarity=0.9,
                rouge_l=0.7,
                rag_latency_ms=100,
                judge_correctness=None,
                judge_faithfulness=None,
                judge_answer_relevancy=None,
            ),
            CaseScores(
                hit_at_k=0.0,
                mrr_at_k=0.0,
                context_precision=0.0,
                context_recall=0.0,
                average_precision_at_k=0.0,
                ndcg_at_k=0.0,
                key_point_recall=0.4,
                answer_similarity=0.5,
                rouge_l=0.3,
                rag_latency_ms=300,
                judge_correctness=None,
                judge_faithfulness=None,
                judge_answer_relevancy=None,
            ),
        ]
    )

    assert summary.case_count == 2
    assert summary.hit_at_k == 0.5
    assert summary.mrr_at_k == 0.5
    assert summary.answer_similarity == 0.7
    assert summary.rouge_l == 0.5
    assert summary.judge_correctness is None
    assert summary.rag_latency_ms == 200
