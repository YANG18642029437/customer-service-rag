from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import settings


def rebuild_vector_store(
    documents: Iterable[Document],
    embeddings: Embeddings,
    *,
    persist_directory: Path | str = settings.chroma_dir,
    collection_name: str = settings.collection_name,
) -> Chroma:
    document_list = list(documents)
    if not document_list:
        raise ValueError("没有可写入向量数据库的文档片段。")

    persist_path = Path(persist_directory)
    persist_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_path))
    existing_collections = {
        collection.name
        for collection in client.list_collections()
    }
    if collection_name in existing_collections:
        client.delete_collection(collection_name)
    return Chroma.from_documents(
        documents=document_list,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=str(persist_path),
    )


def load_vector_store(
    embeddings: Embeddings,
    *,
    persist_directory: Path | str = settings.chroma_dir,
    collection_name: str = settings.collection_name,
) -> Chroma:
    persist_path = Path(persist_directory)
    if not persist_path.is_dir() or not any(persist_path.iterdir()):
        raise FileNotFoundError("向量索引不存在，请先构建知识库索引。")

    store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_path),
        create_collection_if_not_exists=False,
    )
    if not store.get(limit=1)["ids"]:
        raise FileNotFoundError("向量索引为空，请重新构建知识库索引。")
    return store


def load_documents_from_store(store: Chroma) -> list[Document]:
    raw = store.get(include=["documents", "metadatas"])
    contents = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []
    ids = raw.get("ids") or []

    documents: list[Document] = []
    for index, content in enumerate(contents):
        if not isinstance(content, str) or not content.strip():
            continue
        metadata = (
            dict(metadatas[index])
            if index < len(metadatas) and metadatas[index] is not None
            else {}
        )
        if index < len(ids):
            metadata["chroma_id"] = ids[index]
        documents.append(Document(page_content=content, metadata=metadata))
    return documents
