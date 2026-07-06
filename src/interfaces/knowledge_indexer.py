from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.document import IndexBuildResult


@runtime_checkable
class KnowledgeIndexer(Protocol):
    """把 source 中的知识文档构建为可查询索引。"""

    def rebuild(self) -> IndexBuildResult: ...
