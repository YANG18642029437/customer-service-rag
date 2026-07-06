from __future__ import annotations

from typing import Any

from fastapi import Request


def get_question_answering_service(request: Request) -> Any:
    """从应用状态中取得问答服务，便于测试时替换。"""

    return request.app.state.question_answering_service


def get_knowledge_base_service(request: Request) -> Any:
    """从应用状态中取得知识库服务。"""

    return request.app.state.knowledge_base_service


def get_evaluation_service(request: Request) -> Any:
    """从应用状态中取得评估服务。"""

    return request.app.state.evaluation_service
