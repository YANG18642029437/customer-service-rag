from langchain_core.documents import Document
from src.domain.retrieval import RetrievedChunk


def test_evaluate_retrieval_matches_normalized_evidence_and_source():
    from src.domain.evaluation import EvidenceReference, EvaluationItem
    from src.evaluation.metrics.retrieval import evaluate_retrieval

    item = EvaluationItem(
        id="q_001",
        question="为什么时间管理是第一课？",
        reference_answer="参考答案",
        key_points=("关键点",),
        relevant_evidence=(
            EvidenceReference(
                source="时间管理.docx",
                quote="管自己里面的第一个基本功就是“时间管理”",
            ),
            EvidenceReference(
                source="时间管理.docx",
                quote="直接决定了整个地图各个其他工作的执行效率",
            ),
        ),
        difficulty="easy",
        question_type="事实检索",
        eval_focus="定位",
    )
    documents = [
        Document(
            page_content=(
                '管自己里面的第一个基本功就是 "时间管理"。\n'
                "它的水平直接决定了整个地图各个其他工作的执行效率。"
            ),
            metadata={"file_name": "时间管理.docx", "chunk_index": 3},
        ),
        Document(
            page_content="另一个完全无关的课程片段。",
            metadata={"file_name": "其他课程.docx", "chunk_index": 1},
        ),
    ]

    assessment = evaluate_retrieval(item=item, documents=documents)

    assert assessment.context_relevance == (True, False)
    assert assessment.evidence_coverage == (True, True)
    assert assessment.contexts[0].matched_evidence_indexes == (1, 2)
    assert assessment.evidence[0].context_index == 1


def test_evaluate_retrieval_requires_matching_source():
    from src.domain.evaluation import EvidenceReference, EvaluationItem
    from src.evaluation.metrics.retrieval import evaluate_retrieval

    item = EvaluationItem(
        id="q_001",
        question="问题",
        reference_answer="答案",
        key_points=("关键点",),
        relevant_evidence=(
            EvidenceReference(source="正确.docx", quote="同一句原文"),
        ),
        difficulty="easy",
        question_type="事实",
        eval_focus="事实",
    )
    documents = [
        Document(
            page_content="同一句原文",
            metadata={"file_name": "错误.docx", "chunk_index": 0},
        )
    ]

    assessment = evaluate_retrieval(item=item, documents=documents)

    assert assessment.context_relevance == (False,)
    assert assessment.evidence_coverage == (False,)


def test_evaluate_retrieval_marks_duplicate_evidence_contexts_relevant():
    from src.domain.evaluation import EvidenceReference, EvaluationItem
    from src.evaluation.metrics.retrieval import evaluate_retrieval

    item = EvaluationItem(
        id="q_001",
        question="问题",
        reference_answer="答案",
        key_points=("关键点",),
        relevant_evidence=(
            EvidenceReference(source="demo.md", quote="人工证据原文"),
        ),
        difficulty="easy",
        question_type="事实",
        eval_focus="事实",
    )
    documents = [
        Document(
            page_content="片段一包含人工证据原文。",
            metadata={"file_name": "demo.md", "chunk_index": 1},
        ),
        Document(
            page_content="重叠片段也包含人工证据原文。",
            metadata={"file_name": "demo.md", "chunk_index": 2},
        ),
    ]

    assessment = evaluate_retrieval(item=item, documents=documents)

    assert assessment.context_relevance == (True, True)
    assert assessment.evidence_coverage == (True,)
    assert assessment.evidence[0].context_index == 1


def test_evaluate_retrieval_accepts_domain_chunks() -> None:
    from src.domain.evaluation import EvidenceReference, EvaluationItem
    from src.evaluation.metrics.retrieval import evaluate_retrieval

    item = EvaluationItem(
        id="q_domain",
        question="问题",
        reference_answer="答案",
        key_points=("关键点",),
        relevant_evidence=(
            EvidenceReference(source="demo.md", quote="人工证据原文"),
        ),
        difficulty="easy",
        question_type="事实",
        eval_focus="事实",
    )
    chunks = (
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="demo.md",
            content="片段包含人工证据原文。",
            metadata={"file_name": "demo.md", "chunk_index": 0},
        ),
    )

    assessment = evaluate_retrieval(item=item, documents=chunks)

    assert assessment.context_relevance == (True,)
