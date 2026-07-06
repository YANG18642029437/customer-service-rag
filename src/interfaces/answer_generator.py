from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.observability import GeneratedText
from src.domain.retrieval import RetrievedChunk


@runtime_checkable
class AnswerGenerator(Protocol):
    """根据用户问题和检索片段生成回答。"""

    def generate(
        self,
        *,
        question: str,
        chunks: tuple[RetrievedChunk, ...],
    ) -> str | GeneratedText: ...
