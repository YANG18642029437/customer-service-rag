from src.domain.evaluation import EvidenceReference, EvaluationItem
from src.domain.retrieval import RetrievedChunk
from src.evaluation.ragas_evaluator import (
    RagasEvaluator,
    RagasMetricScores,
    build_ragas_sample,
    _metric_objects,
)


def _item() -> EvaluationItem:
    return EvaluationItem(
        id="case-1",
        question="用户想退款怎么办？",
        reference_answer="客服应先核验订单，再按规则退款。",
        key_points=("核验订单", "按规则退款"),
        relevant_evidence=(
            EvidenceReference(source="faq.md", quote="按规则退款"),
        ),
        difficulty="easy",
        question_type="退款流程",
        eval_focus="退款",
    )


def _chunks() -> tuple[RetrievedChunk, ...]:
    return (
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="faq.md",
            content="退款前需要核验订单。",
            metadata={"file_name": "faq.md", "chunk_index": 0},
        ),
        RetrievedChunk(
            chunk_id="chunk-2",
            document_id="faq.md",
            content="符合规则后可以退款。",
            metadata={"file_name": "faq.md", "chunk_index": 1},
        ),
    )


def test_build_ragas_sample_maps_project_case_to_ragas_fields() -> None:
    sample = build_ragas_sample(
        item=_item(),
        answer="先核验订单，再退款。",
        documents=_chunks(),
    )

    assert sample == {
        "user_input": "用户想退款怎么办？",
        "response": "先核验订单，再退款。",
        "retrieved_contexts": [
            "退款前需要核验订单。",
            "符合规则后可以退款。",
        ],
        "reference": "客服应先核验订单，再按规则退款。",
    }


def test_ragas_evaluator_normalizes_metric_scores_from_runner() -> None:
    calls = []

    def runner(*, samples, metrics):
        calls.append({"samples": samples, "metrics": metrics})
        return {
            "faithfulness": 0.8,
            "response_relevancy": 0.7,
            "context_precision": 0.6,
            "context_recall": 0.5,
            "answer_correctness": 0.4,
            "ignored_metric": 0.1,
        }

    evaluator = RagasEvaluator(
        metrics=(
            "faithfulness",
            "response_relevancy",
            "context_precision",
            "context_recall",
            "answer_correctness",
        ),
        runner=runner,
    )

    scores = evaluator.evaluate(
        item=_item(),
        answer="先核验订单，再退款。",
        documents=_chunks(),
    )

    assert scores == RagasMetricScores(
        faithfulness=0.8,
        response_relevancy=0.7,
        context_precision=0.6,
        context_recall=0.5,
        answer_correctness=0.4,
    )
    assert calls == [
        {
            "samples": [
                {
                    "user_input": "用户想退款怎么办？",
                    "response": "先核验订单，再退款。",
                    "retrieved_contexts": [
                        "退款前需要核验订单。",
                        "符合规则后可以退款。",
                    ],
                    "reference": "客服应先核验订单，再按规则退款。",
                }
            ],
            "metrics": (
                "faithfulness",
                "response_relevancy",
                "context_precision",
                "context_recall",
                "answer_correctness",
            ),
        }
    ]


def test_ragas_evaluator_accepts_list_result_from_runner() -> None:
    evaluator = RagasEvaluator(
        metrics=("faithfulness",),
        runner=lambda **_kwargs: [{"faithfulness": 0.9}],
    )

    assert evaluator.evaluate(
        item=_item(),
        answer="先核验订单。",
        documents=_chunks(),
    ).faithfulness == 0.9


def test_ragas_evaluator_normalizes_ragas_native_metric_names() -> None:
    evaluator = RagasEvaluator(
        metrics=("response_relevancy", "context_precision"),
        runner=lambda **_kwargs: {
            "answer_relevancy": 0.77,
            "llm_context_precision_with_reference": 0.66,
        },
    )

    scores = evaluator.evaluate(
        item=_item(),
        answer="先核验订单。",
        documents=_chunks(),
    )

    assert scores.response_relevancy == 0.77
    assert scores.context_precision == 0.66


def test_metric_objects_include_supported_ragas_metrics() -> None:
    metrics = _metric_objects(
        (
            "faithfulness",
            "response_relevancy",
            "context_precision",
            "context_recall",
            "answer_correctness",
        )
    )

    assert [metric.name for metric in metrics] == [
        "faithfulness",
        "answer_relevancy",
        "llm_context_precision_with_reference",
        "context_recall",
        "answer_correctness",
    ]
