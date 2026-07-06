from src.domain.document import IndexBuildResult
from src.services.knowledge_base_service import KnowledgeBaseService


class FakeIndexer:
    def __init__(self) -> None:
        self.calls = 0

    def rebuild(self) -> IndexBuildResult:
        self.calls += 1
        return IndexBuildResult(document_count=4, chunk_count=223)


def test_knowledge_base_service_delegates_rebuild_to_indexer() -> None:
    indexer = FakeIndexer()
    service = KnowledgeBaseService(indexer=indexer)

    result = service.rebuild()

    assert indexer.calls == 1
    assert result == IndexBuildResult(document_count=4, chunk_count=223)
