from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.langchain import LangchainEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from src.adapters.chroma.client import create_chroma_client
from src.adapters.dashscope.embedding import create_embeddings
from src.config import settings
from src.domain.retrieval import RetrievedChunk


class LlamaIndexRetriever:
    """从 LlamaIndex VectorStoreIndex 检索并转换为领域片段。"""

    def __init__(
        self,
        *,
        persist_directory: Path | str = settings.chroma_dir,
        collection_name: str = "customer-service-rag-llamaindex",
        embeddings_factory: Callable[[], Any] = create_embeddings,
        top_k: int = settings.retrieval_k,
    ):
        persist_path = Path(persist_directory)
        if not persist_path.is_dir():
            raise FileNotFoundError("LlamaIndex 向量索引不存在，请先构建知识库。")
        try:
            collection = create_chroma_client(persist_path).get_collection(
                collection_name
            )
        except Exception as exc:
            raise FileNotFoundError(
                "LlamaIndex 向量索引不存在，请先构建知识库。"
            ) from exc

        vector_store = ChromaVectorStore(chroma_collection=collection)
        index = VectorStoreIndex.from_vector_store(
            vector_store,
            embed_model=LangchainEmbedding(embeddings_factory()),
        )
        self._retriever = index.as_retriever(similarity_top_k=top_k)

    def retrieve(self, query: str) -> tuple[RetrievedChunk, ...]:
        results = self._retriever.retrieve(query)
        chunks: list[RetrievedChunk] = []
        for result in results:
            node = result.node
            metadata = dict(node.metadata)
            document_id = str(
                node.ref_doc_id
                or metadata.get("document_id")
                or "unknown-document"
            )
            chunks.append(
                RetrievedChunk(
                    chunk_id=node.node_id,
                    document_id=document_id,
                    content=node.get_content(metadata_mode="none"),
                    metadata=metadata,
                    score=(
                        float(result.score)
                        if result.score is not None
                        else None
                    ),
                )
            )
        return tuple(chunks)
