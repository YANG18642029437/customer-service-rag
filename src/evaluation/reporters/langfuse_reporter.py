from __future__ import annotations

from dataclasses import asdict
from typing import Any


SCORE_NAME_MAP = {
    "hit_at_k": "det_hit_at_k",
    "mrr_at_k": "det_mrr_at_k",
    "context_precision": "det_context_precision",
    "context_recall": "det_context_recall",
    "average_precision_at_k": "det_average_precision_at_k",
    "ndcg_at_k": "det_ndcg_at_k",
    "key_point_recall": "det_key_point_recall",
    "answer_similarity": "det_answer_similarity",
    "rouge_l": "det_rouge_l",
    "rag_latency_ms": "perf_rag_latency_ms",
    "judge_correctness": "judge_correctness",
    "judge_faithfulness": "judge_faithfulness",
    "judge_answer_relevancy": "judge_answer_relevancy",
    "ragas_faithfulness": "ragas_faithfulness",
    "ragas_response_relevancy": "ragas_response_relevancy",
    "ragas_context_precision": "ragas_context_precision",
    "ragas_context_recall": "ragas_context_recall",
    "ragas_answer_correctness": "ragas_answer_correctness",
}


def publish_evaluation_scores(run: Any, *, client: Any) -> int:
    """Publish case-level numeric evaluation scores to Langfuse traces."""

    published = 0
    for case in run.cases:
        if not case.trace_id:
            continue
        metadata = _case_metadata(run, case)
        for field_name, value in asdict(case.scores).items():
            if value is None:
                continue
            score_name = SCORE_NAME_MAP.get(field_name)
            if score_name is None:
                continue
            client.create_score(
                trace_id=case.trace_id,
                name=score_name,
                value=float(value),
                metadata=metadata,
            )
            published += 1
    flush = getattr(client, "flush", None)
    if callable(flush):
        flush()
    return published


def _case_metadata(run: Any, case: Any) -> dict[str, Any]:
    return {
        "dataset_name": run.dataset_name,
        "case_id": case.id,
        "difficulty": case.difficulty,
        "question_type": case.question_type,
        "eval_focus": case.eval_focus,
        "generated_at": run.generated_at,
        "configuration": dict(run.configuration),
    }
