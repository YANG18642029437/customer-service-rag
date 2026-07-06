import logging

from src.domain.retrieval import RetrievedChunk
from src.workflows.rag_workflow import build_rag_workflow


class FakeQuestionRewriter:
    def __init__(
        self,
        variants: tuple[str, ...] = (
            "高价值工作优先级规则是什么？",
            "日计划先安排什么任务？",
        ),
    ) -> None:
        self.queries: list[str] = []
        self._variants = variants

    def rewrite(self, question: str) -> tuple[str, ...]:
        self.queries.append(question)
        return self._variants


class FakeRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def retrieve(self, query: str) -> tuple[RetrievedChunk, ...]:
        self.queries.append(query)
        first = RetrievedChunk(
            chunk_id="chunk-1",
            document_id="时间管理.docx",
            content="高价值工作应该优先进入日计划。",
            metadata={"file_name": "时间管理.docx", "chunk_index": 1},
        )
        if query == "日计划应该优先安排什么？":
            return (first,)
        return (
            first,
            RetrievedChunk(
                chunk_id="chunk-2",
                document_id="时间管理.docx",
                content="重要且不紧急的任务需要提前规划。",
                metadata={"file_name": "时间管理.docx", "chunk_index": 2},
            ),
        )


class FakeReranker:
    def __init__(self) -> None:
        self.calls: list[
            tuple[str, tuple[RetrievedChunk, ...], int]
        ] = []

    def rerank(
        self,
        *,
        query: str,
        chunks: tuple[RetrievedChunk, ...],
        top_n: int,
    ) -> tuple[RetrievedChunk, ...]:
        self.calls.append((query, chunks, top_n))
        return tuple(reversed(chunks))[:top_n]


class FakeGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[RetrievedChunk, ...]]] = []

    def generate(
        self,
        *,
        question: str,
        chunks: tuple[RetrievedChunk, ...],
    ) -> str:
        self.calls.append((question, chunks))
        return "应该优先安排高价值工作。"


def test_rag_workflow_retrieves_then_generates_with_domain_chunks() -> None:
    question_rewriter = FakeQuestionRewriter()
    retriever = FakeRetriever()
    generator = FakeGenerator()
    workflow = build_rag_workflow(
        question_rewriter=question_rewriter,
        retriever=retriever,
        generator=generator,
    )

    result = workflow.invoke({"question": "日计划应该优先安排什么？"})

    assert question_rewriter.queries == ["日计划应该优先安排什么？"]
    assert result["rewritten_questions"] == (
        "日计划应该优先安排什么？",
        "高价值工作优先级规则是什么？",
        "日计划先安排什么任务？",
    )
    assert retriever.queries == [
        "日计划应该优先安排什么？",
        "高价值工作优先级规则是什么？",
        "日计划先安排什么任务？",
    ]
    assert generator.calls == [
        ("日计划应该优先安排什么？", result["chunks"])
    ]
    assert result["answer"] == "应该优先安排高价值工作。"
    assert [chunk.chunk_id for chunk in result["chunks"]] == [
        "chunk-1",
        "chunk-2",
    ]
    assert [step.node_id for step in result["workflow_trace"]] == [
        "rewrite_question",
        "retrieve",
        "generate",
    ]
    assert result["workflow_trace"][0].output["queries"] == list(
        result["rewritten_questions"]
    )


def test_rag_workflow_nodes_return_named_partial_updates() -> None:
    workflow = build_rag_workflow(
        question_rewriter=FakeQuestionRewriter(variants=("怎么安排日计划？",)),
        retriever=FakeRetriever(),
        generator=FakeGenerator(),
    )

    updates = list(
        workflow.stream(
            {"question": "什么是高价值工作？"},
            stream_mode="updates",
        )
    )

    assert list(updates[0]) == ["rewrite_question"]
    assert list(updates[1]) == ["retrieve"]
    assert list(updates[2]) == ["generate"]
    assert "rewritten_questions" in updates[0]["rewrite_question"]
    assert "workflow_trace" in updates[0]["rewrite_question"]
    assert "chunks" in updates[1]["retrieve"]
    assert "workflow_trace" in updates[1]["retrieve"]
    assert "answer" in updates[2]["generate"]
    assert "workflow_trace" in updates[2]["generate"]


def test_rag_workflow_globally_reranks_merged_candidates_before_generation() -> None:
    reranker = FakeReranker()
    generator = FakeGenerator()
    workflow = build_rag_workflow(
        question_rewriter=FakeQuestionRewriter(),
        retriever=FakeRetriever(),
        reranker=reranker,
        generator=generator,
        final_top_k=1,
    )

    result = workflow.invoke({"question": "日计划应该优先安排什么？"})

    assert len(reranker.calls) == 1
    rerank_query, rerank_chunks, top_n = reranker.calls[0]
    assert rerank_query == "日计划应该优先安排什么？"
    assert [chunk.chunk_id for chunk in rerank_chunks] == [
        "chunk-1",
        "chunk-2",
    ]
    assert top_n == 1
    assert [chunk.chunk_id for chunk in result["chunks"]] == ["chunk-2"]
    assert [chunk.chunk_id for chunk in generator.calls[0][1]] == ["chunk-2"]
    assert [step.node_id for step in result["workflow_trace"]] == [
        "rewrite_question",
        "retrieve",
        "rerank",
        "generate",
    ]


def test_rag_workflow_logs_retrieval_and_generation_stages(caplog) -> None:
    workflow = build_rag_workflow(
        question_rewriter=FakeQuestionRewriter(variants=("怎么安排日计划？",)),
        retriever=FakeRetriever(),
        generator=FakeGenerator(),
    )
    caplog.set_level(logging.INFO, logger="rag.performance")

    workflow.invoke({"question": "什么是高价值工作？"})

    assert "event=rag_question_rewrite_finished" in caplog.text
    assert "rewritten_questions=2" in caplog.text
    assert "rewrite_ms=" in caplog.text
    assert "event=rag_retrieval_finished" in caplog.text
    assert "question_chars=9" in caplog.text
    assert "queries=2" in caplog.text
    assert "chunks=2" in caplog.text
    assert "retrieval_ms=" in caplog.text
    assert "event=rag_generation_finished" in caplog.text
    assert "context_chunks=2" in caplog.text
    assert "answer_chars=12" in caplog.text
    assert "generation_ms=" in caplog.text
