import csv
import json

import pytest
from src.domain.answer import RAGQueryResult
from src.domain.retrieval import RetrievedChunk


class FakeQuestionAnsweringService:
    def __init__(self):
        self.questions = []

    def query(self, *, question, with_hybrid, with_reranker):
        self.questions.append(question)
        latency_ms = 100.0 if len(self.questions) == 1 else 300.0
        return RAGQueryResult(
            answer=f"回答：{question}",
            latency_ms=latency_ms,
            documents=(),
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            trace_id=f"trace-{len(self.questions)}",
            chunks=(
                RetrievedChunk(
                    chunk_id="relevant",
                    document_id="时间管理.docx",
                    content="相关上下文",
                    metadata={"file_name": "时间管理.docx", "chunk_index": 1},
                ),
                RetrievedChunk(
                    chunk_id="irrelevant",
                    document_id="时间管理.docx",
                    content="无关上下文",
                    metadata={"file_name": "时间管理.docx", "chunk_index": 5},
                ),
            ),
        )


class FakeJudge:
    def evaluate(self, *, item, answer, documents):
        from src.adapters.dashscope.evaluation_judge import JudgeAssessment

        return JudgeAssessment(
            context_relevance=(True, False),
            key_point_coverage=tuple(True for _ in item.key_points),
            correctness=0.8,
            faithfulness=0.9,
            answer_relevancy=1.0,
            overall_reason="回答质量良好",
            context_reasons=("包含答案", "不相关"),
            key_point_reasons=tuple("已覆盖" for _ in item.key_points),
        )


class FakeAnswerEvaluator:
    def evaluate(self, *, item, answer):
        from src.evaluation.metrics.answer import AnswerAssessment

        return AnswerAssessment(
            answer_similarity=0.75,
            rouge_l=0.6,
            key_point_coverage=tuple(True for _ in item.key_points),
            key_point_similarities=tuple(
                0.8 for _ in item.key_points
            ),
            key_point_text_coverages=tuple(
                0.9 for _ in item.key_points
            ),
            key_point_reasons=tuple(
                "向量相似度达到阈值" for _ in item.key_points
            ),
        )


class FakeRagasEvaluator:
    def evaluate(self, *, item, answer, documents):
        from src.evaluation.ragas_evaluator import RagasMetricScores

        return RagasMetricScores(
            faithfulness=0.8,
            response_relevancy=0.7,
            context_precision=0.6,
            context_recall=0.5,
        )


def _dataset():
    from src.domain.evaluation import (
        EvidenceReference,
        EvaluationDataset,
        EvaluationItem,
    )

    return EvaluationDataset(
        dataset_name="demo_v1",
        source_document="时间管理.docx",
        language="zh-CN",
        description="demo",
        evaluation_dimensions=("事实准确性",),
        items=(
            EvaluationItem(
                id="q_001",
                question="问题一",
                reference_answer="答案一",
                key_points=("关键点一", "关键点二"),
                relevant_evidence=(
                    EvidenceReference(
                        source="时间管理.docx",
                        quote="相关上下文",
                    ),
                ),
                difficulty="easy",
                question_type="事实检索",
                eval_focus="事实",
            ),
            EvaluationItem(
                id="q_002",
                question="问题二",
                reference_answer="答案二",
                key_points=("关键点三",),
                relevant_evidence=(
                    EvidenceReference(
                        source="时间管理.docx",
                        quote="相关上下文",
                    ),
                ),
                difficulty="medium",
                question_type="概念理解",
                eval_focus="概念",
            ),
        ),
    )


def test_run_evaluation_aggregates_scores_and_latency():
    from src.evaluation.runner import run_evaluation

    service = FakeQuestionAnsweringService()

    run = run_evaluation(
        dataset=_dataset(),
        question_answering_service=service,
        answer_evaluator=FakeAnswerEvaluator(),
        judge=None,
        configuration={"top_k": 2},
        with_hybrid=True,
        with_reranker=True,
    )

    assert service.questions == ["问题一", "问题二"]
    assert len(run.cases) == 2
    assert run.summary.hit_at_k == 1.0
    assert run.summary.mrr_at_k == 1.0
    assert run.summary.context_precision == 0.5
    assert run.summary.context_recall == 1.0
    assert run.summary.key_point_recall == 1.0
    assert run.summary.answer_similarity == 0.75
    assert run.summary.rouge_l == 0.6
    assert run.summary.judge_correctness is None
    assert run.summary.rag_latency_ms == pytest.approx(200)
    assert run.cases[0].contexts[0].relevant is True
    assert run.cases[0].contexts[1].relevant is False
    assert run.cases[0].trace_id == "trace-1"
    assert run.cases[0].key_points[0].similarity == 0.8
    assert run.cases[0].key_points[0].text_coverage == 0.9


def test_run_evaluation_includes_optional_judge_scores():
    from src.evaluation.runner import run_evaluation

    run = run_evaluation(
        dataset=_dataset(),
        question_answering_service=FakeQuestionAnsweringService(),
        answer_evaluator=FakeAnswerEvaluator(),
        judge=FakeJudge(),
        configuration={"top_k": 2},
        with_hybrid=True,
        with_reranker=True,
    )

    assert run.summary.judge_correctness == 0.8
    assert run.summary.judge_faithfulness == 0.9
    assert run.summary.judge_answer_relevancy == 1.0
    assert run.cases[0].judge_reason == "回答质量良好"


def test_run_evaluation_includes_optional_ragas_scores():
    from src.evaluation.runner import run_evaluation

    run = run_evaluation(
        dataset=_dataset(),
        question_answering_service=FakeQuestionAnsweringService(),
        answer_evaluator=FakeAnswerEvaluator(),
        judge=None,
        ragas_evaluator=FakeRagasEvaluator(),
        configuration={"top_k": 2},
        with_hybrid=True,
        with_reranker=True,
    )

    assert run.summary.ragas_faithfulness == 0.8
    assert run.summary.ragas_response_relevancy == 0.7
    assert run.summary.ragas_context_precision == 0.6
    assert run.summary.ragas_context_recall == 0.5
    assert run.summary.ragas_answer_correctness is None
    assert run.cases[0].scores.ragas_faithfulness == 0.8
    assert run.cases[0].scores.ragas_context_recall == 0.5


def test_write_evaluation_reports_creates_json_and_summary_csv(tmp_path):
    from src.evaluation.runner import run_evaluation, write_evaluation_reports

    run = run_evaluation(
        dataset=_dataset(),
        question_answering_service=FakeQuestionAnsweringService(),
        answer_evaluator=FakeAnswerEvaluator(),
        judge=None,
        configuration={"top_k": 2, "embedding_model": "demo"},
        with_hybrid=True,
        with_reranker=True,
    )

    reports = write_evaluation_reports(
        run,
        output_dir=tmp_path,
        report_stem="demo-report",
    )

    detail = json.loads(reports.detail_json.read_text(encoding="utf-8"))
    with reports.summary_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert detail["dataset_name"] == "demo_v1"
    assert len(detail["cases"]) == 2
    assert detail["cases"][0]["contexts"][0]["relevant"] is True
    assert detail["cases"][0]["scores"]["answer_similarity"] == 0.75
    assert rows[0]["case_count"] == "2"
    assert rows[0]["hit_at_k"] == "1.0"
    assert rows[0]["embedding_model"] == "demo"
