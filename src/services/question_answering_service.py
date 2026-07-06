from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from time import perf_counter
from typing import Any

from src.domain.answer import (
    RAGQueryResult,
    RAGStreamDone,
    RAGStreamEvent,
    RAGStreamMetadata,
    RAGStreamToken,
    RetrievedDocument,
    WorkflowTraceStep,
)
from src.domain.observability import LLMGenerationTrace
from src.domain.retrieval import RetrievedChunk
from src.logging_config import (
    log_performance,
    new_request_id,
    rag_request_context,
)
from src.observability.rag_tracer import NullRAGTracer


WorkflowFactory = Callable[..., Any]
Clock = Callable[[], float]
RequestIdFactory = Callable[[], str]


class QuestionAnsweringService:
    """执行、缓存并流式输出单轮 RAG 工作流。"""

    def __init__(
        self,
        *,
        workflow_factory: WorkflowFactory,
        clock: Clock = perf_counter,
        request_id_factory: RequestIdFactory = new_request_id,
        rag_tracer: Any | None = None,
    ):
        self._workflow_factory = workflow_factory
        self._clock = clock
        self._request_id_factory = request_id_factory
        self._rag_tracer = rag_tracer or NullRAGTracer()
        self._workflows: dict[tuple[bool, bool], Any] = {}

    def query(
        self,
        *,
        question: str,
        with_hybrid: bool,
        with_reranker: bool,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> RAGQueryResult:
        normalized_question = _normalize_question(question)
        request_id = self._request_id_factory()

        with rag_request_context(request_id):
            trace_metadata = {
                "request_id": request_id,
                "with_hybrid": with_hybrid,
                "with_reranker": with_reranker,
            }
            _add_identity_metadata(
                trace_metadata,
                user_id=user_id,
                session_id=session_id,
            )
            trace = self._rag_tracer.start_query(
                question=normalized_question,
                user_id=user_id,
                session_id=session_id,
                metadata=trace_metadata,
            )
            log_performance(
                "rag_query_started",
                question_chars=len(normalized_question),
                hybrid=with_hybrid,
                reranker=with_reranker,
            )
            workflow = self._workflow_for(
                with_hybrid=with_hybrid,
                with_reranker=with_reranker,
            )
            started_at = self._clock()
            workflow_result = workflow.invoke({"question": normalized_question})
            latency_ms = round((self._clock() - started_at) * 1000, 3)
            chunks = tuple(workflow_result.get("chunks", ()))
            workflow_trace = _workflow_trace_tuple(
                workflow_result.get("workflow_trace")
            )
            generation_traces = _generation_trace_tuple(
                workflow_result.get("generation_traces")
            )
            trace.finish(
                answer=str(workflow_result.get("answer", "")),
                chunks=chunks,
                latency_ms=latency_ms,
                workflow_trace=workflow_trace,
                generation_traces=generation_traces,
                metadata=trace_metadata,
            )
            trace.flush()
            log_performance(
                "rag_query_finished",
                total_ms=latency_ms,
                documents=len(chunks),
                answer_chars=len(str(workflow_result.get("answer", ""))),
                hybrid=with_hybrid,
                reranker=with_reranker,
            )

        return RAGQueryResult(
            answer=str(workflow_result.get("answer", "")),
            latency_ms=latency_ms,
            documents=_to_retrieved_documents(chunks),
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            chunks=chunks,
            workflow_trace=workflow_trace,
            trace_id=trace.trace_id,
        )

    def stream(
        self,
        *,
        question: str,
        with_hybrid: bool,
        with_reranker: bool,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> Iterator[RAGStreamEvent]:
        normalized_question = _normalize_question(question)
        request_id = self._request_id_factory()
        with rag_request_context(request_id):
            workflow = self._workflow_for(
                with_hybrid=with_hybrid,
                with_reranker=with_reranker,
            )
        return self._stream_workflow(
            workflow=workflow,
            question=normalized_question,
            with_hybrid=with_hybrid,
            with_reranker=with_reranker,
            request_id=request_id,
            user_id=user_id,
            session_id=session_id,
        )

    def _stream_workflow(
        self,
        *,
        workflow: Any,
        question: str,
        with_hybrid: bool,
        with_reranker: bool,
        request_id: str,
        user_id: str | None,
        session_id: str | None,
    ) -> Iterator[RAGStreamEvent]:
        with rag_request_context(request_id):
            trace_metadata = {
                "request_id": request_id,
                "with_hybrid": with_hybrid,
                "with_reranker": with_reranker,
                "streaming": True,
            }
            _add_identity_metadata(
                trace_metadata,
                user_id=user_id,
                session_id=session_id,
            )
            trace = self._rag_tracer.start_query(
                question=question,
                user_id=user_id,
                session_id=session_id,
                metadata=trace_metadata,
            )
            started_at = self._clock()
            retrieval_finished_at: float | None = None
            first_token_at: float | None = None
            chunks: tuple[RetrievedChunk, ...] = ()
            documents: tuple[RetrievedDocument, ...] = ()
            workflow_trace: tuple[WorkflowTraceStep, ...] = ()
            generation_traces: tuple[LLMGenerationTrace, ...] = ()
            retrieval_metadata_sent = False
            answer_parts: list[str] = []
            final_answer = ""

            log_performance(
                "rag_stream_started",
                request_id=request_id,
                hybrid=with_hybrid,
                reranker=with_reranker,
            )
            for mode, data in workflow.stream(
                {"question": question},
                stream_mode=["updates", "messages"],
                version="v1",
            ):
                if mode == "updates":
                    for node_update in data.values():
                        if isinstance(node_update, dict):
                            workflow_trace = (
                                workflow_trace
                                + _workflow_trace_tuple(
                                    node_update.get("workflow_trace")
                                )
                            )
                            generation_traces = (
                                generation_traces
                                + _generation_trace_tuple(
                                    node_update.get("generation_traces")
                                )
                            )

                    retrieve_update = data.get("retrieve", {})
                    if isinstance(retrieve_update, dict):
                        raw_chunks = retrieve_update.get("chunks")
                        if isinstance(raw_chunks, (tuple, list)):
                            chunks = tuple(raw_chunks)
                            documents = _to_retrieved_documents(chunks)
                            retrieval_finished_at = self._clock()
                            log_performance(
                                "rag_retrieval_finished",
                                request_id=request_id,
                                retrieval_ms=(
                                    retrieval_finished_at - started_at
                                )
                                * 1000,
                                documents=len(documents),
                            )
                            yield RAGStreamMetadata(
                                documents=documents,
                                with_hybrid=with_hybrid,
                                with_reranker=with_reranker,
                                workflow_trace=workflow_trace,
                            )
                            retrieval_metadata_sent = True

                    rerank_update = data.get("rerank", {})
                    if isinstance(rerank_update, dict):
                        raw_chunks = rerank_update.get("chunks")
                        if isinstance(raw_chunks, (tuple, list)):
                            chunks = tuple(raw_chunks)
                            documents = _to_retrieved_documents(chunks)
                            yield RAGStreamMetadata(
                                documents=documents,
                                with_hybrid=with_hybrid,
                                with_reranker=with_reranker,
                                workflow_trace=workflow_trace,
                            )
                            retrieval_metadata_sent = True

                    generate_update = data.get("generate", {})
                    if isinstance(generate_update, dict):
                        if not retrieval_metadata_sent and chunks:
                            yield RAGStreamMetadata(
                                documents=documents,
                                with_hybrid=with_hybrid,
                                with_reranker=with_reranker,
                                workflow_trace=workflow_trace,
                            )
                            retrieval_metadata_sent = True
                        answer = generate_update.get("answer")
                        if isinstance(answer, str):
                            final_answer = answer
                    continue

                if mode != "messages":
                    continue
                message, metadata = data
                if metadata.get("langgraph_node") != "generate":
                    continue
                content = _stream_message_content(message)
                if not content:
                    continue
                answer_parts.append(content)
                if first_token_at is None:
                    first_token_at = self._clock()
                    log_performance(
                        "rag_first_token",
                        request_id=request_id,
                        ttft_ms=(first_token_at - started_at) * 1000,
                        model_wait_ms=(
                            (first_token_at - retrieval_finished_at) * 1000
                            if retrieval_finished_at is not None
                            else -1.0
                        ),
                    )
                yield RAGStreamToken(content=content)

            finished_at = self._clock()
            latency_ms = round((finished_at - started_at) * 1000, 3)
            log_performance(
                "rag_stream_finished",
                request_id=request_id,
                generation_ms=(
                    (finished_at - first_token_at) * 1000
                    if first_token_at is not None
                    else 0.0
                ),
                total_ms=latency_ms,
                token_events=len(answer_parts),
                answer_chars=len(final_answer or "".join(answer_parts)),
            )
            trace.finish(
                answer=final_answer or "".join(answer_parts),
                chunks=chunks,
                latency_ms=latency_ms,
                workflow_trace=workflow_trace,
                generation_traces=generation_traces,
                metadata=trace_metadata,
            )
            trace.flush()
            yield RAGStreamDone(
                result=RAGQueryResult(
                    answer=final_answer or "".join(answer_parts),
                    latency_ms=latency_ms,
                    documents=documents,
                    with_hybrid=with_hybrid,
                    with_reranker=with_reranker,
                    chunks=chunks,
                    workflow_trace=workflow_trace,
                    trace_id=trace.trace_id,
                )
            )

    def _workflow_for(
        self,
        *,
        with_hybrid: bool,
        with_reranker: bool,
    ) -> Any:
        key = (with_hybrid, with_reranker)
        workflow = self._workflows.get(key)
        if workflow is None:
            log_performance(
                "graph_cache_miss",
                hybrid=with_hybrid,
                reranker=with_reranker,
            )
            workflow = self._workflow_factory(
                with_hybrid=with_hybrid,
                with_reranker=with_reranker,
            )
            self._workflows[key] = workflow
        else:
            log_performance(
                "graph_cache_hit",
                hybrid=with_hybrid,
                reranker=with_reranker,
            )
        return workflow


def _to_retrieved_documents(
    chunks: tuple[RetrievedChunk, ...],
) -> tuple[RetrievedDocument, ...]:
    return tuple(
        _to_retrieved_document(chunk, rank=index)
        for index, chunk in enumerate(chunks, start=1)
    )


def _to_retrieved_document(
    chunk: RetrievedChunk,
    *,
    rank: int,
    preview_chars: int = 360,
) -> RetrievedDocument:
    metadata = chunk.metadata
    source = metadata.get("file_name") or metadata.get("source")
    file_name = Path(str(source)).name if source else "未知来源"
    return RetrievedDocument(
        rank=rank,
        file_name=file_name,
        chunk_index=_metadata_int(metadata.get("chunk_index"), default=0),
        preview=_preview(chunk.content, limit=preview_chars),
        retrieval_sources=_metadata_strings(
            metadata.get("retrieval_sources")
        ),
        bm25_rank=_metadata_optional_int(metadata.get("bm25_rank")),
        vector_rank=_metadata_optional_int(metadata.get("vector_rank")),
        rerank_score=_metadata_optional_float(
            metadata.get("rerank_score")
        ),
    )


def _normalize_question(question: str) -> str:
    normalized = question.strip()
    if not normalized:
        raise ValueError("问题不能为空。")
    return normalized


def _stream_message_content(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""

    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "".join(parts)


def _workflow_trace_tuple(value: Any) -> tuple[WorkflowTraceStep, ...]:
    if isinstance(value, WorkflowTraceStep):
        return (value,)
    if not isinstance(value, (tuple, list)):
        return ()
    return tuple(item for item in value if isinstance(item, WorkflowTraceStep))


def _generation_trace_tuple(value: Any) -> tuple[LLMGenerationTrace, ...]:
    if isinstance(value, LLMGenerationTrace):
        return (value,)
    if not isinstance(value, (tuple, list)):
        return ()
    return tuple(item for item in value if isinstance(item, LLMGenerationTrace))


def _add_identity_metadata(
    metadata: dict[str, Any],
    *,
    user_id: str | None,
    session_id: str | None,
) -> None:
    if user_id is not None:
        metadata["user_id"] = user_id
    if session_id is not None:
        metadata["session_id"] = session_id


def _preview(content: str, *, limit: int) -> str:
    normalized = " ".join(content.split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit]}..."


def _metadata_strings(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,)
    if not isinstance(value, (tuple, list, set)):
        return ()
    return tuple(str(item) for item in value if isinstance(item, str))


def _metadata_int(value: Any, *, default: int) -> int:
    parsed = _metadata_optional_int(value)
    return parsed if parsed is not None else default


def _metadata_optional_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _metadata_optional_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None
