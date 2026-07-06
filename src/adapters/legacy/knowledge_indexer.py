from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.adapters.chroma.collection import rebuild_vector_store
from src.adapters.dashscope.embedding import create_embeddings
from src.adapters.legacy.document_reader import load_documents, split_documents
from src.domain.document import IndexBuildResult
from src.config import settings


DocumentLoader = Callable[[Path | str], list[Document]]
DocumentSplitter = Callable[[Iterable[Document]], list[Document]]
EmbeddingsFactory = Callable[[], Any]
VectorStoreRebuilder = Callable[[Iterable[Document], Any], Any]


class LegacyKnowledgeIndexer:
    """使用当前 LangChain 切片与 Chroma 全量重建知识库。"""

    def __init__(
        self,
        *,
        source_dir: Path | str = settings.source_dir,
        document_loader: DocumentLoader = load_documents,
        document_splitter: DocumentSplitter = split_documents,
        embeddings_factory: EmbeddingsFactory = create_embeddings,
        vector_store_rebuilder: VectorStoreRebuilder = rebuild_vector_store,
    ):
        self._source_dir = source_dir
        self._document_loader = document_loader
        self._document_splitter = document_splitter
        self._embeddings_factory = embeddings_factory
        self._vector_store_rebuilder = vector_store_rebuilder

    def rebuild(self) -> IndexBuildResult:
        documents = self._document_loader(self._source_dir)
        chunks = self._document_splitter(documents)
        embeddings = self._embeddings_factory()
        self._vector_store_rebuilder(chunks, embeddings)
        return IndexBuildResult(
            document_count=len(documents),
            chunk_count=len(chunks),
        )
