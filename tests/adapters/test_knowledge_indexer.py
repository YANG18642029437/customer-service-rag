from langchain_core.documents import Document

from src.adapters.legacy.knowledge_indexer import LegacyKnowledgeIndexer


def test_legacy_knowledge_indexer_coordinates_existing_ingestion_steps() -> None:
    documents = [Document(page_content="原始文档")]
    chunks = [Document(page_content="切片一"), Document(page_content="切片二")]
    embeddings = object()
    calls = []

    indexer = LegacyKnowledgeIndexer(
        source_dir="/knowledge",
        document_loader=lambda path: (
            calls.append(("load", path)) or documents
        ),
        document_splitter=lambda value: (
            calls.append(("split", value)) or chunks
        ),
        embeddings_factory=lambda: embeddings,
        vector_store_rebuilder=lambda value, model: calls.append(
            ("rebuild", value, model)
        ),
    )

    result = indexer.rebuild()

    assert result.document_count == 1
    assert result.chunk_count == 2
    assert calls == [
        ("load", "/knowledge"),
        ("split", documents),
        ("rebuild", chunks, embeddings),
    ]
