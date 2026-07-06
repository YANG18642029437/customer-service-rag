from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class RAGQueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    with_hybrid: bool = True
    with_reranker: bool = True
    user_id: str | None = Field(default=None, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("问题不能为空。")
        return normalized

    @field_validator("user_id", "session_id")
    @classmethod
    def validate_optional_identifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None


class RetrievedDocumentResponse(BaseModel):
    rank: int
    file_name: str
    chunk_index: int
    preview: str
    retrieval_sources: list[str]
    bm25_rank: int | None
    vector_rank: int | None
    rerank_score: float | None


class WorkflowTraceStepResponse(BaseModel):
    node_id: str
    title: str
    input: dict[str, Any]
    output: dict[str, Any]


class RAGQueryResponse(BaseModel):
    answer: str
    latency_ms: float
    with_hybrid: bool
    with_reranker: bool
    trace_id: str | None = None
    documents: list[RetrievedDocumentResponse]
    workflow_trace: list[WorkflowTraceStepResponse]
