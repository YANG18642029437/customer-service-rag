from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.domain.retrieval import RetrievedChunk
from src.domain.evaluation import JudgeAssessment
from src.evaluation.metrics.answer import AnswerAssessment
from src.evaluation.dataset_loader import (
    EvaluationDataset,
    EvaluationItem,
)
from src.evaluation.metrics.retrieval import (
    RetrievalAssessment,
    evaluate_retrieval,
)
from src.evaluation.metrics.aggregate import (
    CaseScores,
    SummaryScores,
    average_scores,
    calculate_case_metrics,
)
from src.evaluation.reporters.csv_reporter import write_summary_report
from src.evaluation.reporters.json_reporter import write_detail_report


@dataclass(frozen=True)
class EvaluatedContext:
    index: int
    file_name: str
    chunk_index: int
    content: str
    relevant: bool
    reason: str


@dataclass(frozen=True)
class EvaluatedKeyPoint:
    index: int
    text: str
    covered: bool
    similarity: float
    text_coverage: float
    reason: str


@dataclass(frozen=True)
class CaseEvaluation:
    """一条问题从 RAG 执行到各评估器输出的完整明细。"""

    id: str
    trace_id: str | None
    question: str
    reference_answer: str
    answer: str
    difficulty: str
    question_type: str
    eval_focus: str
    contexts: tuple[EvaluatedContext, ...]
    key_points: tuple[EvaluatedKeyPoint, ...]
    scores: CaseScores
    judge_reason: str | None


@dataclass(frozen=True)
class EvaluationRun:
    """一次评估运行的配置、汇总指标和逐题结果。"""

    dataset_name: str
    source_document: str
    generated_at: str
    configuration: dict[str, Any]
    summary: SummaryScores
    cases: tuple[CaseEvaluation, ...]


@dataclass(frozen=True)
class EvaluationReports:
    detail_json: Path
    summary_csv: Path


@dataclass(frozen=True)
class EvaluationArtifacts:
    run: EvaluationRun
    reports: EvaluationReports


ProgressCallback = Callable[[int, int, CaseEvaluation], None]


def _evaluated_contexts(
    chunks: tuple[RetrievedChunk, ...],
    assessment: RetrievalAssessment,
) -> tuple[EvaluatedContext, ...]:
    contexts = []
    for index, chunk in enumerate(chunks, start=1):
        contexts.append(
            EvaluatedContext(
                index=index,
                file_name=str(chunk.metadata.get(
                    "file_name",
                    "未知来源",
                )),
                chunk_index=int(chunk.metadata.get("chunk_index", 0)),
                content=chunk.content,
                relevant=assessment.context_relevance[index - 1],
                reason=assessment.contexts[index - 1].reason,
            )
        )
    return tuple(contexts)


def _evaluated_key_points(
    item: EvaluationItem,
    assessment: AnswerAssessment,
) -> tuple[EvaluatedKeyPoint, ...]:
    return tuple(
        EvaluatedKeyPoint(
            index=index,
            text=key_point,
            covered=assessment.key_point_coverage[index - 1],
            similarity=assessment.key_point_similarities[index - 1],
            text_coverage=(
                assessment.key_point_text_coverages[index - 1]
            ),
            reason=assessment.key_point_reasons[index - 1],
        )
        for index, key_point in enumerate(item.key_points, start=1)
    )


def run_evaluation(
    *,
    dataset: EvaluationDataset,
    question_answering_service: Any,
    answer_evaluator: Any,
    judge: Any | None,
    configuration: dict[str, Any],
    with_hybrid: bool,
    with_reranker: bool,
    ragas_evaluator: Any | None = None,
    on_case_complete: ProgressCallback | None = None,
) -> EvaluationRun:
    """逐条运行 RAG，并汇总检索与答案指标。

    主流程分为三部分：
    1. 正式 QuestionAnsweringService 生成 chunks 和 answer；
    2. 确定性证据匹配与向量/ROUGE 答案评估；
    3. 可选 Qwen Judge 仅提供辅助诊断，不影响默认客观指标。

    latency 只统计真实 RAG 推理时间，不包含离线评估器耗时，更接近线上体验。
    """

    cases = []
    total = len(dataset.items)

    # 遍历所有的评估数据
    for position, item in enumerate(dataset.items, start=1):
        result = question_answering_service.query(
            question=item.question,
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
        )
        chunks = tuple(result.chunks)
        answer = result.answer
        rag_latency_ms = result.latency_ms

        # 检索和答案分开评估，便于定位问题来自“没有找对”还是“没有答好”。

        # 1.评估检索
        retrieval_assessment = evaluate_retrieval(
            item=item,
            documents=chunks,
        )

        # 2.评估回答
        answer_assessment = answer_evaluator.evaluate(
            item=item,
            answer=answer,
        )


        judge_assessment: JudgeAssessment | None = None
        if judge is not None:
            # Judge 不参与默认指标，只在显式启用时增加一个模型视角的诊断。
            judge_assessment = judge.evaluate(
                item=item,
                answer=answer,
                documents=chunks,
            )

        ragas_assessment = None
        if ragas_evaluator is not None:
            # RAGAS 作为离线语义评估补充，不替代确定性业务指标。
            ragas_assessment = ragas_evaluator.evaluate(
                item=item,
                answer=answer,
                documents=chunks,
            )

        # 根据评估结果
        retrieval_scores = calculate_case_metrics(
            context_relevance=list(
                retrieval_assessment.context_relevance
            ),
            evidence_coverage=list(
                retrieval_assessment.evidence_coverage
            ),
            key_point_coverage=list(
                answer_assessment.key_point_coverage
            ),
        )

        # 返回分数
        scores = CaseScores(
            hit_at_k=retrieval_scores.hit_at_k,
            mrr_at_k=retrieval_scores.mrr_at_k,
            context_precision=retrieval_scores.context_precision,
            context_recall=retrieval_scores.context_recall,
            average_precision_at_k=(
                retrieval_scores.average_precision_at_k
            ),
            ndcg_at_k=retrieval_scores.ndcg_at_k,
            key_point_recall=retrieval_scores.key_point_recall,
            answer_similarity=answer_assessment.answer_similarity,
            rouge_l=answer_assessment.rouge_l,
            rag_latency_ms=rag_latency_ms,
            judge_correctness=(
                judge_assessment.correctness
                if judge_assessment is not None
                else None
            ),
            judge_faithfulness=(
                judge_assessment.faithfulness
                if judge_assessment is not None
                else None
            ),
            judge_answer_relevancy=(
                judge_assessment.answer_relevancy
                if judge_assessment is not None
                else None
            ),
            ragas_faithfulness=(
                ragas_assessment.faithfulness
                if ragas_assessment is not None
                else None
            ),
            ragas_response_relevancy=(
                ragas_assessment.response_relevancy
                if ragas_assessment is not None
                else None
            ),
            ragas_context_precision=(
                ragas_assessment.context_precision
                if ragas_assessment is not None
                else None
            ),
            ragas_context_recall=(
                ragas_assessment.context_recall
                if ragas_assessment is not None
                else None
            ),
            ragas_answer_correctness=(
                ragas_assessment.answer_correctness
                if ragas_assessment is not None
                else None
            ),
        )

        # 每个评估的例子对象
        case = CaseEvaluation(
            id=item.id,
            trace_id=result.trace_id,
            question=item.question,
            reference_answer=item.reference_answer,
            answer=answer,
            difficulty=item.difficulty,
            question_type=item.question_type,
            eval_focus=item.eval_focus,
            contexts=_evaluated_contexts(
                chunks,
                retrieval_assessment,
            ),
            key_points=_evaluated_key_points(
                item,
                answer_assessment,
            ),
            scores=scores,
            judge_reason=(
                judge_assessment.overall_reason
                if judge_assessment is not None
                else None
            ),
        )
        cases.append(case)

        # 执行callback返回
        if on_case_complete is not None:
            on_case_complete(position, total, case)

    # 返回所有的结果
    return EvaluationRun(
        dataset_name=dataset.dataset_name,
        source_document=dataset.source_document,
        generated_at=datetime.now(timezone.utc).isoformat(),
        configuration=dict(configuration),
        summary=average_scores(case.scores for case in cases),
        cases=tuple(cases),
    )


def write_evaluation_reports(
    run: EvaluationRun,
    *,
    output_dir: Path | str,
    report_stem: str | None = None,
) -> EvaluationReports:
    """写出 JSON 逐题明细和 CSV 汇总，便于分析及多次实验对比。"""

    reports_dir = Path(output_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if report_stem is None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report_stem = f"{run.dataset_name}-{timestamp}"

    detail_json = write_detail_report(
        run,
        output_dir=reports_dir,
        report_stem=report_stem,
    )
    summary_csv = write_summary_report(
        run,
        output_dir=reports_dir,
        report_stem=report_stem,
    )

    return EvaluationReports(
        detail_json=detail_json,
        summary_csv=summary_csv,
    )
