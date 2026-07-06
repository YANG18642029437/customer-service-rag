from __future__ import annotations

from hashlib import sha256
from typing import Any

from langchain_core.documents import Document

from src.domain.retrieval import RetrievedChunk


class LegacyRetrieverAdapter:
    """把现有 LangChain Retriever 转换为项目 Retriever 接口。"""

    def __init__(self, *, base_retriever: Any):
        self._base_retriever = base_retriever

    def retrieve(self, query: str) -> tuple[RetrievedChunk, ...]:
        documents = self._base_retriever.invoke(query)
        return tuple(_to_retrieved_chunk(document) for document in documents)


def _to_retrieved_chunk(document: Document) -> RetrievedChunk:
    metadata = dict(document.metadata)
    document_id = str(
        metadata.get("document_id")
        or metadata.get("source")
        or metadata.get("file_name")
        or "unknown-document"
    )
    chunk_id = str(metadata.get("chroma_id") or "")
    if not chunk_id:
        identity = "\x1f".join(
            (
                document_id,
                str(metadata.get("chunk_index", 0)),
                document.page_content,
            )
        )
        chunk_id = sha256(identity.encode("utf-8")).hexdigest()[:24]

    score = metadata.get("rerank_score")
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=document.page_content,
        metadata=metadata,
        score=float(score) if isinstance(score, (int, float)) else None,
    )
