import pytest


class FakeEmbeddings:
    def __init__(self, vectors):
        self.vectors = vectors
        self.inputs = []

    def embed_documents(self, texts):
        self.inputs.append(texts)
        return self.vectors


def test_rouge_l_f1_uses_longest_common_subsequence():
    from src.evaluation.metrics.answer import rouge_l_f1

    score = rouge_l_f1(
        "时间管理需要持续提升时间ROI",
        "时间管理的目标是提升时间ROI",
    )

    assert 0 < score < 1
    assert rouge_l_f1("完全一致", "完全一致") == 1.0


def test_embedding_answer_evaluator_scores_reference_and_key_points():
    from src.evaluation.metrics.answer import EmbeddingAnswerEvaluator
    from src.domain.evaluation import EvidenceReference, EvaluationItem

    embeddings = FakeEmbeddings(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [0.8, 0.2],
            [0.0, 1.0],
            [0.8, 0.2],
            [-1.0, 0.0],
        ]
    )
    evaluator = EmbeddingAnswerEvaluator(
        embeddings,
        key_point_similarity_threshold=0.65,
        key_point_text_coverage_threshold=0.75,
    )
    item = EvaluationItem(
        id="q_001",
        question="问题",
        reference_answer="参考答案",
        key_points=("已覆盖关键点", "未覆盖关键点"),
        relevant_evidence=(
            EvidenceReference(source="demo.md", quote="证据"),
        ),
        difficulty="easy",
        question_type="事实",
        eval_focus="事实",
    )

    assessment = evaluator.evaluate(
        item=item,
        answer="第一句实际答案。\n第二句补充内容。",
    )

    assert assessment.answer_similarity == pytest.approx(1.0)
    assert assessment.key_point_coverage == (True, False)
    assert assessment.key_point_similarities[0] == pytest.approx(1.0)
    assert len(assessment.key_point_text_coverages) == 2
    assert embeddings.inputs == [
        [
            "第一句实际答案。\n第二句补充内容。",
            "参考答案",
            "第一句实际答案",
            "第二句补充内容",
            "已覆盖关键点",
            "未覆盖关键点",
        ]
    ]
