from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.embeddings.langchain import LangchainEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.adapters.dashscope.embedding import create_embeddings
from src.adapters.chroma.client import create_chroma_client
from src.adapters.llamaindex.document_reader import load_documents
from src.config import settings
from src.domain.document import IndexBuildResult


def _stable_node_id(index: int, document: BaseNode) -> str:
    return f"{document.id_}:{index}"


class LlamaIndexKnowledgeIndexer:
    """使用 IngestionPipeline 增量写入本地 Chroma。"""

    def __init__(
        self,
        *,
        source_dir: Path | str = settings.source_dir,
        persist_directory: Path | str = settings.chroma_dir,
        collection_name: str = "customer-service-rag-llamaindex",
        docstore_path: Path | str | None = None,
        embeddings_factory: Callable[[], Any] = create_embeddings,
        chunk_size: int = settings.chunk_size,
        chunk_overlap: int = settings.chunk_overlap,
    ):
        self._source_dir = Path(source_dir)
        self._persist_directory = Path(persist_directory)
        self._collection_name = collection_name
        self._docstore_path = Path(
            docstore_path
            or self._persist_directory / "llamaindex-docstore.json"
        )
        self._embeddings_factory = embeddings_factory
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def rebuild(self) -> IndexBuildResult:
        documents = load_documents(self._source_dir)
        self._persist_directory.mkdir(parents=True, exist_ok=True)
        collection = create_chroma_client(
            self._persist_directory
        ).get_or_create_collection(self._collection_name)
        vector_store = ChromaVectorStore(chroma_collection=collection)
        docstore = self._load_docstore()
        pipeline = IngestionPipeline(
            transformations=[
                SentenceSplitter(
                    chunk_size=self._chunk_size,
                    chunk_overlap=self._chunk_overlap,
                    id_func=_stable_node_id,
                ),
                LangchainEmbedding(self._embeddings_factory()),
            ],
            vector_store=vector_store,
            docstore=docstore,
            docstore_strategy=DocstoreStrategy.UPSERTS_AND_DELETE,
        )
        nodes = pipeline.run(documents=documents)
        self._docstore_path.parent.mkdir(parents=True, exist_ok=True)
        docstore.persist(str(self._docstore_path))
        return IndexBuildResult(
            document_count=len(documents),
            chunk_count=len(nodes),
        )

    def _load_docstore(self) -> SimpleDocumentStore:
        if self._docstore_path.is_file():
            return SimpleDocumentStore.from_persist_path(
                str(self._docstore_path)
            )
        return SimpleDocumentStore()
