from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.retrieval import RetrievedChunk


@runtime_checkable
class Retriever(Protocol):
    """根据问题召回知识库片段。"""

    def retrieve(self, query: str) -> tuple[RetrievedChunk, ...]: ...
