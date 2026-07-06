from langchain_core.documents import Document
from src.domain.retrieval import RetrievedChunk


class FakeStructuredModel:
    def __init__(self, result):
        self.result = result
        self.invocations = []

    def invoke(self, messages):
        self.invocations.append(messages)
        return self.result


class FakeChatModel:
    def __init__(self, result):
        self.structured_model = FakeStructuredModel(result)
        self.schema = None
        self.method = None

    def with_structured_output(self, schema, *, method):
        self.schema = schema
        self.method = method
        return self.structured_model


def test_qwen_judge_returns_index_aligned_assessment():
    from src.domain.evaluation import EvidenceReference, EvaluationItem
    from src.adapters.dashscope.evaluation_judge import (
        ContextJudgment,
        EvaluationJudgment,
        KeyPointJudgment,
        QwenEvaluationJudge,
    )

    result = EvaluationJudgment(
        contexts=[
            ContextJudgment(
                context_index=2,
                relevant=True,
                reason="第二段包含答案",
            )
        ],
        key_points=[
            KeyPointJudgment(
                key_point_index=1,
                covered=True,
                reason="答案覆盖关键点一",
            )
        ],
        correctness=0.8,
        faithfulness=0.9,
        answer_relevancy=1.0,
        overall_reason="整体回答较好",
    )
    model = FakeChatModel(result)
    judge = QwenEvaluationJudge(model)
    item = EvaluationItem(
        id="q_001",
        question="时间管理是什么？",
        reference_answer="时间管理强调提升时间 ROI。",
        key_points=("提升时间 ROI", "持续迭代"),
        relevant_evidence=(
            EvidenceReference(source="a.docx", quote="时间 ROI"),
        ),
        difficulty="easy",
        question_type="核心定义",
        eval_focus="定义",
    )
    documents = [
        Document(
            page_content="无关片段。",
            metadata={"file_name": "a.docx", "chunk_index": 0},
        ),
        Document(
            page_content="时间管理需要持续提升时间 ROI。",
            metadata={"file_name": "a.docx", "chunk_index": 1},
        ),
    ]

    assessment = judge.evaluate(
        item=item,
        answer="时间管理要持续提升时间 ROI。",
        documents=documents,
    )

    assert model.method == "json_mode"
    assert assessment.context_relevance == (False, True)
    assert assessment.key_point_coverage == (True, False)
    assert assessment.correctness == 0.8
    assert assessment.faithfulness == 0.9
    assert assessment.answer_relevancy == 1.0

    prompt = "\n".join(
        str(message.content)
        for message in model.structured_model.invocations[0]
    )
    assert "时间管理是什么？" in prompt
    assert "提升时间 ROI" in prompt
    assert "上下文 2" in prompt
    assert '"contexts"' in prompt


def test_qwen_judge_rejects_out_of_range_indexes():
    from src.domain.evaluation import EvidenceReference, EvaluationItem
    from src.adapters.dashscope.evaluation_judge import (
        ContextJudgment,
        EvaluationJudgment,
        QwenEvaluationJudge,
    )

    result = EvaluationJudgment(
        contexts=[
            ContextJudgment(
                context_index=3,
                relevant=True,
                reason="越界",
            )
        ],
        key_points=[],
        correctness=0.0,
        faithfulness=0.0,
        answer_relevancy=0.0,
        overall_reason="无",
    )
    judge = QwenEvaluationJudge(FakeChatModel(result))
    item = EvaluationItem(
        id="q_001",
        question="问题",
        reference_answer="答案",
        key_points=("关键点",),
        relevant_evidence=(
            EvidenceReference(source="a.docx", quote="证据"),
        ),
        difficulty="easy",
        question_type="事实",
        eval_focus="事实",
    )

    assessment = judge.evaluate(
        item=item,
        answer="回答",
        documents=(
            RetrievedChunk(
                chunk_id="chunk-1",
                document_id="a.docx",
                content="一个片段",
                metadata={"file_name": "a.docx", "chunk_index": 0},
            ),
        ),
    )

    assert assessment.context_relevance == (False,)
    assert assessment.key_point_coverage == (False,)
