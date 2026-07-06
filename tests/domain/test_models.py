from dataclasses import FrozenInstanceError

import pytest

from src.domain.answer import (
    RAGQueryResult,
    RAGStreamDone,
    RAGStreamMetadata,
    RAGStreamToken,
    RetrievedDocument,
    WorkflowTraceStep,
)
from src.domain.document import IndexBuildResult
from src.domain.retrieval import RetrievedChunk


def test_retrieved_chunk_is_an_immutable_framework_neutral_value() -> None:
    chunk = RetrievedChunk(
        chunk_id="doc-1:3",
        document_id="doc-1",
        content="时间管理是对注意力和行动的管理。",
        metadata={"source": "时间管理.docx", "chunk_index": 3},
        score=0.92,
    )

    assert chunk.content.startswith("时间管理")
    assert chunk.metadata["chunk_index"] == 3
    with pytest.raises(FrozenInstanceError):
        chunk.score = 0.5  # type: ignore[misc]


def test_answer_models_preserve_the_existing_api_result_shape() -> None:
    document = RetrievedDocument(
        rank=1,
        file_name="时间管理.docx",
        chunk_index=3,
        preview="时间管理是对注意力和行动的管理。",
        retrieval_sources=("vector", "bm25"),
        bm25_rank=2,
        vector_rank=1,
        rerank_score=0.95,
    )
    result = RAGQueryResult(
        answer="时间管理的核心是管理注意力和行动。",
        latency_ms=123.4,
        documents=(document,),
        with_hybrid=True,
        with_reranker=True,
        workflow_trace=(
            WorkflowTraceStep(
                node_id="rewrite_question",
                title="改写用户问题",
                input={"question": "什么是时间管理？"},
                output={"queries": ["什么是时间管理？"]},
            ),
        ),
    )

    assert RAGStreamMetadata(
        documents=(document,),
        with_hybrid=True,
        with_reranker=True,
        workflow_trace=result.workflow_trace,
    ).documents == (document,)
    assert result.workflow_trace[0].output["queries"] == ["什么是时间管理？"]
    assert RAGStreamToken(content="时间").content == "时间"
    assert RAGStreamDone(result=result).result is result


def test_index_build_result_reports_document_and_chunk_counts() -> None:
    result = IndexBuildResult(document_count=4, chunk_count=223)

    assert result.document_count == 4
    assert result.chunk_count == 223
