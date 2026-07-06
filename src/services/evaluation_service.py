from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.evaluation.dataset_loader import load_evaluation_dataset
from src.evaluation.runner import (
    EvaluationArtifacts,
    ProgressCallback,
    run_evaluation,
    write_evaluation_reports,
)
from src.evaluation.reporters.langfuse_reporter import (
    publish_evaluation_scores,
)
from src.config import settings


class EvaluationService:
    """使用正式问答服务运行数据集评估并生成报告。"""

    def __init__(
        self,
        *,
        question_answering_service: Any,
        embeddings_factory: Callable[[], Any],
        answer_evaluator_factory: Callable[[Any], Any],
        judge_factory: Callable[[], Any],
        ragas_evaluator_factory: Callable[[], Any] | None = None,
        langfuse_client_factory: Callable[[], Any] | None = None,
        langfuse_score_publisher: Callable[..., int] = (
            publish_evaluation_scores
        ),
        dataset_loader: Callable[[Path | str], Any] = load_evaluation_dataset,
        evaluation_runner: Callable[..., Any] = run_evaluation,
        report_writer: Callable[..., Any] = write_evaluation_reports,
    ):
        self._question_answering_service = question_answering_service
        self._dataset_loader = dataset_loader
        self._embeddings_factory = embeddings_factory
        self._answer_evaluator_factory = answer_evaluator_factory
        self._judge_factory = judge_factory
        self._ragas_evaluator_factory = ragas_evaluator_factory
        self._langfuse_client_factory = langfuse_client_factory
        self._langfuse_score_publisher = langfuse_score_publisher
        self._evaluation_runner = evaluation_runner
        self._report_writer = report_writer

    def evaluate(
        self,
        *,
        dataset_path: Path | str = settings.evaluation_dataset_path,
        output_dir: Path | str = settings.evaluation_reports_dir,
        with_judge: bool = False,
        with_ragas: bool = False,
        publish_to_langfuse: bool = False,
        with_reranker: bool = settings.rerank_enabled,
        with_hybrid: bool = settings.hybrid_enabled,
        on_case_complete: ProgressCallback | None = None,
    ) -> EvaluationArtifacts:
        dataset = self._dataset_loader(dataset_path)
        embeddings = self._embeddings_factory()
        answer_evaluator = self._answer_evaluator_factory(embeddings)
        judge = self._judge_factory() if with_judge else None
        ragas_evaluator = (
            self._ragas_evaluator_factory()
            if with_ragas and self._ragas_evaluator_factory is not None
            else None
        )
        run = self._evaluation_runner(
            dataset=dataset,
            question_answering_service=self._question_answering_service,
            answer_evaluator=answer_evaluator,
            judge=judge,
            configuration=_evaluation_configuration(
                with_judge=with_judge,
                with_ragas=with_ragas,
                with_reranker=with_reranker,
                with_hybrid=with_hybrid,
            ),
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            ragas_evaluator=ragas_evaluator,
            on_case_complete=on_case_complete,
        )
        reports = self._report_writer(run, output_dir=output_dir)
        if publish_to_langfuse and self._langfuse_client_factory is not None:
            try:
                self._langfuse_score_publisher(
                    run,
                    client=self._langfuse_client_factory(),
                )
            except Exception:
                pass
        return EvaluationArtifacts(run=run, reports=reports)


def _evaluation_configuration(
    *,
    with_judge: bool,
    with_ragas: bool,
    with_reranker: bool,
    with_hybrid: bool,
) -> dict[str, Any]:
    return {
        "top_k": settings.retrieval_k,
        "retrieval_backend": settings.retrieval_backend,
        "embedding_model": settings.embedding_model,
        "chat_model": settings.chat_model,
        "judge_model": settings.chat_model if with_judge else None,
        "rerank_enabled": with_reranker,
        "rerank_model": settings.rerank_model if with_reranker else None,
        "rerank_candidate_k": (
            settings.rerank_candidate_k if with_reranker else None
        ),
        "hybrid_enabled": with_hybrid,
        "bm25_candidate_k": settings.bm25_candidate_k if with_hybrid else None,
        "hybrid_candidate_k": (
            settings.hybrid_candidate_k if with_hybrid else None
        ),
        "evaluation_mode": (
            "deterministic_with_judge" if with_judge else "deterministic"
        ),
        "ragas_enabled": with_ragas,
        "ragas_metrics": list(settings.ragas_metrics) if with_ragas else [],
        "key_point_similarity_threshold": (
            settings.key_point_similarity_threshold
        ),
        "key_point_text_coverage_threshold": (
            settings.key_point_text_coverage_threshold
        ),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
