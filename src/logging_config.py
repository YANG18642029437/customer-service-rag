from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator
from uuid import uuid4


PERFORMANCE_LOGGER_NAME = "rag.performance"
_REQUEST_ID: ContextVar[str] = ContextVar("rag_request_id", default="-")
_HANDLER_MARKER = "_rag_performance_handler"


def new_request_id() -> str:
    """生成便于在本地日志中检索的短请求 ID。"""

    return uuid4().hex[:12]


@contextmanager
def rag_request_context(request_id: str) -> Iterator[None]:
    """让同一次 RAG 请求内的跨模块日志共享 request_id。"""

    token = _REQUEST_ID.set(request_id)
    try:
        yield
    finally:
        _REQUEST_ID.reset(token)


def log_performance(
    event: str,
    *,
    request_id: str | None = None,
    **fields: Any,
) -> None:
    """输出单行 key=value 性能日志，方便本地检索和后续日志采集。"""

    values = [
        f"event={event}",
        f"request_id={request_id or _REQUEST_ID.get()}",
    ]
    values.extend(
        f"{name}={_format_value(value)}" for name, value in fields.items()
    )
    logging.getLogger(PERFORMANCE_LOGGER_NAME).info(" ".join(values))


def configure_performance_logging() -> None:
    """给本地 FastAPI 服务安装一次性能日志输出器。"""

    logger = logging.getLogger(PERFORMANCE_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    if any(
        getattr(handler, _HANDLER_MARKER, False)
        for handler in logger.handlers
    ):
        return

    handler = logging.StreamHandler()
    setattr(handler, _HANDLER_MARKER, True)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)s %(name)s %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    logger.addHandler(handler)


def _format_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.1f}"
    if isinstance(value, bool):
        return str(value).lower()
    return str(value).replace(" ", "_")
