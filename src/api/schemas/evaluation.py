from __future__ import annotations

from pydantic import BaseModel


class EvaluationRequest(BaseModel):
    dataset_path: str | None = None
    output_dir: str | None = None
    with_judge: bool = False
    with_ragas: bool = False
    publish_to_langfuse: bool = False
    with_hybrid: bool = True
    with_reranker: bool = True


class EvaluationResponse(BaseModel):
    dataset_name: str
    summary: dict[str, int | float | None]
    detail_report: str
    summary_report: str
