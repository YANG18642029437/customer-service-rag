from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from src.api.dependencies import get_question_answering_service
from src.api.schemas.chat import (
    RAGQueryRequest,
    RAGQueryResponse,
    RetrievedDocumentResponse,
    WorkflowTraceStepResponse,
)
from src.domain.answer import (
    RAGQueryResult,
    RAGStreamDone,
    RAGStreamEvent,
    RAGStreamMetadata,
    RAGStreamToken,
    RetrievedDocument,
    WorkflowTraceStep,
)


router = APIRouter(prefix="/api")
QuestionService = Annotated[Any, Depends(get_question_answering_service)]


@router.post("/rag/query", response_model=RAGQueryResponse)
async def query_rag(
    request: RAGQueryRequest,
    service: QuestionService,
) -> RAGQueryResponse:
    try:
        result = await run_in_threadpool(
            service.query,
            question=request.question,
            with_hybrid=request.with_hybrid,
            with_reranker=request.with_reranker,
            user_id=request.user_id,
            session_id=request.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return _query_response(result)


@router.post("/rag/query/stream")
def stream_rag(
    request: RAGQueryRequest,
    service: QuestionService,
) -> StreamingResponse:
    try:
        events = service.stream(
            question=request.question,
            with_hybrid=request.with_hybrid,
            with_reranker=request.with_reranker,
            user_id=request.user_id,
            session_id=request.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return StreamingResponse(
        _encode_ndjson(events),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _query_response(result: RAGQueryResult) -> RAGQueryResponse:
    return RAGQueryResponse(
        answer=result.answer,
        latency_ms=result.latency_ms,
        with_hybrid=result.with_hybrid,
        with_reranker=result.with_reranker,
        trace_id=result.trace_id,
        documents=[
            _document_response(document) for document in result.documents
        ],
        workflow_trace=[
            _workflow_trace_response(step) for step in result.workflow_trace
        ],
    )


def _document_response(
    document: RetrievedDocument,
) -> RetrievedDocumentResponse:
    return RetrievedDocumentResponse(
        rank=document.rank,
        file_name=document.file_name,
        chunk_index=document.chunk_index,
        preview=document.preview,
        retrieval_sources=list(document.retrieval_sources),
        bm25_rank=document.bm25_rank,
        vector_rank=document.vector_rank,
        rerank_score=document.rerank_score,
    )


def _workflow_trace_response(
    step: WorkflowTraceStep,
) -> WorkflowTraceStepResponse:
    return WorkflowTraceStepResponse(
        node_id=step.node_id,
        title=step.title,
        input=dict(step.input),
        output=dict(step.output),
    )


def _encode_ndjson(events: Iterable[RAGStreamEvent]) -> Iterable[str]:
    try:
        for event in events:
            yield _json_line(_stream_event_payload(event))
    except Exception as exc:
        yield _json_line({"type": "error", "message": str(exc)})


def _stream_event_payload(event: RAGStreamEvent) -> dict[str, Any]:
    if isinstance(event, RAGStreamToken):
        return {"type": "token", "content": event.content}
    if isinstance(event, RAGStreamMetadata):
        return {
            "type": "metadata",
            "with_hybrid": event.with_hybrid,
            "with_reranker": event.with_reranker,
            "documents": [
                _document_response(document).model_dump()
                for document in event.documents
            ],
            "workflow_trace": [
                _workflow_trace_response(step).model_dump()
                for step in event.workflow_trace
            ],
        }
    if isinstance(event, RAGStreamDone):
        return {"type": "done", **_query_response(event.result).model_dump()}
    raise TypeError(f"不支持的流事件类型：{type(event).__name__}")


def _json_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
