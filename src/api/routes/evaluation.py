from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.concurrency import run_in_threadpool

from src.api.dependencies import get_evaluation_service
from src.api.schemas.evaluation import EvaluationRequest, EvaluationResponse
from src.config import settings


router = APIRouter(prefix="/api/evaluations")
EvaluationDependency = Annotated[Any, Depends(get_evaluation_service)]


@router.post("/run", response_model=EvaluationResponse)
async def run_evaluation(
    request: EvaluationRequest,
    service: EvaluationDependency,
) -> EvaluationResponse:
    try:
        artifacts = await run_in_threadpool(
            service.evaluate,
            dataset_path=(
                request.dataset_path or settings.evaluation_dataset_path
            ),
            output_dir=request.output_dir or settings.evaluation_reports_dir,
            with_judge=request.with_judge,
            with_ragas=request.with_ragas,
            publish_to_langfuse=request.publish_to_langfuse,
            with_hybrid=request.with_hybrid,
            with_reranker=request.with_reranker,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return EvaluationResponse(
        dataset_name=artifacts.run.dataset_name,
        summary=asdict(artifacts.run.summary),
        detail_report=str(artifacts.reports.detail_json),
        summary_report=str(artifacts.reports.summary_csv),
    )
