from __future__ import annotations

from typing import Any

from fastapi import FastAPI

from src.api.routes.chat import router as chat_router
from src.api.routes.evaluation import router as evaluation_router
from src.api.routes.knowledge_base import router as knowledge_base_router
from src.container import (
    create_evaluation_service,
    create_knowledge_base_service,
    create_question_answering_service,
)
from src.logging_config import configure_performance_logging


def create_app(
    *,
    service: Any | None = None,
    knowledge_base_service: Any | None = None,
    evaluation_service: Any | None = None,
) -> FastAPI:
    """创建本地 RAG 调试台使用的 FastAPI 应用。"""

    configure_performance_logging()
    application = FastAPI(
        title="LangGraph RAG Debug API",
        version="0.1.0",
    )
    question_service = (
        service if service is not None else create_question_answering_service()
    )
    application.state.question_answering_service = question_service

    application.state.knowledge_base_service = (
        knowledge_base_service
        if knowledge_base_service is not None
        else create_knowledge_base_service()
    )

    application.state.evaluation_service = (
        evaluation_service
        if evaluation_service is not None
        else create_evaluation_service(question_service)
    )

    @application.get("/api/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    application.include_router(chat_router)
    application.include_router(knowledge_base_router)
    application.include_router(evaluation_router)
    return application


app = create_app()
