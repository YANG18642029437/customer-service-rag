from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from src.api.dependencies import get_knowledge_base_service
from src.api.schemas.knowledge_base import IndexBuildResponse


router = APIRouter(prefix="/api/knowledge-base")
KnowledgeBaseDependency = Annotated[
    Any,
    Depends(get_knowledge_base_service),
]


@router.post("/rebuild", response_model=IndexBuildResponse)
async def rebuild_knowledge_base(
    service: KnowledgeBaseDependency,
) -> IndexBuildResponse:
    try:
        result = await run_in_threadpool(service.rebuild)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return IndexBuildResponse(
        document_count=result.document_count,
        chunk_count=result.chunk_count,
    )
