from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.retrieval import RetrievedChunk


@runtime_checkable
class Reranker(Protocol):
    """对候选片段重新排序并截取最终上下文。"""

    def rerank(
        self,
        *,
        query: str,
        chunks: tuple[RetrievedChunk, ...],
        top_n: int,
    ) -> tuple[RetrievedChunk, ...]: ...
