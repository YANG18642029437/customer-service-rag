from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from src.domain.retrieval import RetrievedChunk


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    """前端调试面板展示的一条检索结果。"""

    rank: int
    file_name: str
    chunk_index: int
    preview: str
    retrieval_sources: tuple[str, ...]
    bm25_rank: int | None
    vector_rank: int | None
    rerank_score: float | None


@dataclass(frozen=True, slots=True)
class WorkflowTraceStep:
    """一次 RAG 工作流节点的调试输入输出。"""

    node_id: str
    title: str
    input: Mapping[str, Any]
    output: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class RAGQueryResult:
    """一次单轮 RAG 请求的 API 无关结果。"""

    answer: str
    latency_ms: float
    documents: tuple[RetrievedDocument, ...]
    with_hybrid: bool
    with_reranker: bool
    chunks: tuple[RetrievedChunk, ...] = ()
    workflow_trace: tuple[WorkflowTraceStep, ...] = ()
    trace_id: str | None = None


@dataclass(frozen=True, slots=True)
class RAGStreamMetadata:
    """检索完成后发送给调用方的证据元数据。"""

    documents: tuple[RetrievedDocument, ...]
    with_hybrid: bool
    with_reranker: bool
    workflow_trace: tuple[WorkflowTraceStep, ...] = ()


@dataclass(frozen=True, slots=True)
class RAGStreamToken:
    """模型实时生成的一小段文本。"""

    content: str


@dataclass(frozen=True, slots=True)
class RAGStreamDone:
    """图执行完成后的完整结果。"""

    result: RAGQueryResult


RAGStreamEvent = RAGStreamMetadata | RAGStreamToken | RAGStreamDone
