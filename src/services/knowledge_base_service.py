from __future__ import annotations

from src.domain.document import IndexBuildResult
from src.interfaces.knowledge_indexer import KnowledgeIndexer


class KnowledgeBaseService:
    """对外提供知识库索引管理能力。"""

    def __init__(self, *, indexer: KnowledgeIndexer):
        self._indexer = indexer

    def rebuild(self) -> IndexBuildResult:
        return self._indexer.rebuild()
