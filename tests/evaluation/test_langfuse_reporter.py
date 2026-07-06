from src.evaluation.metrics.aggregate import CaseScores, SummaryScores
from src.evaluation.reporters.langfuse_reporter import (
    publish_evaluation_scores,
)
from src.evaluation.runner import CaseEvaluation, EvaluationRun


class FakeLangfuseScoreClient:
    def __init__(self):
        self.scores = []
        self.flushed = False

    def create_score(self, **kwargs):
        self.scores.append(kwargs)

    def flush(self):
        self.flushed = True


def _scores() -> CaseScores:
    return CaseScores(
        hit_at_k=1.0,
        mrr_at_k=1.0,
        context_precision=0.5,
        context_recall=0.75,
        average_precision_at_k=0.8,
        ndcg_at_k=0.9,
        key_point_recall=0.66,
        answer_similarity=0.7,
        rouge_l=0.6,
        rag_latency_ms=123.0,
        judge_correctness=None,
        judge_faithfulness=0.91,
        judge_answer_relevancy=None,
        ragas_faithfulness=0.82,
        ragas_response_relevancy=0.73,
        ragas_context_precision=None,
        ragas_context_recall=0.64,
        ragas_answer_correctness=None,
    )


def test_publish_evaluation_scores_writes_numeric_scores_to_trace() -> None:
    client = FakeLangfuseScoreClient()
    run = EvaluationRun(
        dataset_name="customer_service_eval_v1",
        source_document="faq",
        generated_at="2026-06-25T00:00:00+00:00",
        configuration={"retrieval_backend": "legacy"},
        summary=SummaryScores(
            case_count=1,
            hit_at_k=1.0,
            mrr_at_k=1.0,
            context_precision=0.5,
            context_recall=0.75,
            average_precision_at_k=0.8,
            ndcg_at_k=0.9,
            key_point_recall=0.66,
            answer_similarity=0.7,
            rouge_l=0.6,
            rag_latency_ms=123.0,
            judge_correctness=None,
            judge_faithfulness=0.91,
            judge_answer_relevancy=None,
            ragas_faithfulness=0.82,
            ragas_response_relevancy=0.73,
            ragas_context_precision=None,
            ragas_context_recall=0.64,
            ragas_answer_correctness=None,
        ),
        cases=(
            CaseEvaluation(
                id="case-1",
                trace_id="trace-1",
                question="怎么退款？",
                reference_answer="按规则退款。",
                answer="可以退款。",
                difficulty="easy",
                question_type="退款",
                eval_focus="流程",
                contexts=(),
                key_points=(),
                scores=_scores(),
                judge_reason=None,
            ),
        ),
    )

    published = publish_evaluation_scores(run, client=client)

    assert published == 14
    assert {score["name"] for score in client.scores} == {
        "det_hit_at_k",
        "det_mrr_at_k",
        "det_context_precision",
        "det_context_recall",
        "det_average_precision_at_k",
        "det_ndcg_at_k",
        "det_key_point_recall",
        "det_answer_similarity",
        "det_rouge_l",
        "perf_rag_latency_ms",
        "judge_faithfulness",
        "ragas_faithfulness",
        "ragas_response_relevancy",
        "ragas_context_recall",
    }
    assert all(score["trace_id"] == "trace-1" for score in client.scores)
    assert client.scores[0]["metadata"] == {
        "dataset_name": "customer_service_eval_v1",
        "case_id": "case-1",
        "difficulty": "easy",
        "question_type": "退款",
        "eval_focus": "流程",
        "generated_at": "2026-06-25T00:00:00+00:00",
        "configuration": {"retrieval_backend": "legacy"},
    }
    assert client.flushed is True


def test_publish_evaluation_scores_skips_cases_without_trace_id() -> None:
    client = FakeLangfuseScoreClient()
    run = EvaluationRun(
        dataset_name="demo",
        source_document="demo",
        generated_at="2026-06-25T00:00:00+00:00",
        configuration={},
        summary=SummaryScores(
            case_count=0,
            hit_at_k=0.0,
            mrr_at_k=0.0,
            context_precision=0.0,
            context_recall=0.0,
            average_precision_at_k=0.0,
            ndcg_at_k=0.0,
            key_point_recall=0.0,
            answer_similarity=0.0,
            rouge_l=0.0,
            rag_latency_ms=0.0,
            judge_correctness=None,
            judge_faithfulness=None,
            judge_answer_relevancy=None,
        ),
        cases=(
            CaseEvaluation(
                id="case-1",
                trace_id=None,
                question="问题",
                reference_answer="答案",
                answer="答案",
                difficulty="easy",
                question_type="事实",
                eval_focus="事实",
                contexts=(),
                key_points=(),
                scores=_scores(),
                judge_reason=None,
            ),
        ),
    )

    assert publish_evaluation_scores(run, client=client) == 0
    assert client.scores == []
    assert client.flushed is True
