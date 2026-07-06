from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import docx2txt
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.adapters.excel_reader import read_xlsx_content
from src.config import settings


SUPPORTED_SUFFIXES = {".md", ".docx", ".xlsx"}


def _load_file(path: Path) -> list[Document]:
    if path.suffix.lower() == ".md":
        content = path.read_text(encoding="utf-8")
    elif path.suffix.lower() == ".docx":
        content = docx2txt.process(str(path))
    elif path.suffix.lower() == ".xlsx":
        content = read_xlsx_content(path)
    else:
        return []

    return [
        Document(
            page_content=content,
            metadata={
                "source": str(path.resolve()),
                "file_name": path.name,
                "file_type": path.suffix.lower().lstrip("."),
            },
        )
    ]


def load_documents(source_dir: Path | str) -> list[Document]:
    source_path = Path(source_dir)
    if not source_path.is_dir():
        raise ValueError(f"知识库目录不存在：{source_path}")

    paths = sorted(
        path
        for path in source_path.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    documents = [
        document
        for path in paths
        for document in _load_file(path)
        if document.page_content.strip()
    ]
    if not documents:
        raise ValueError(
            f"在 {source_path} 中未找到可读取的 Markdown、DOCX 或 XLSX 文档。"
        )
    return documents


def split_documents(
    documents: Iterable[Document],
    *,
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )

    chunks: list[Document] = []
    for document in documents:
        document_chunks = splitter.split_documents([document])
        for chunk_index, chunk in enumerate(document_chunks):
            chunk.metadata["chunk_index"] = chunk_index
        chunks.extend(document_chunks)
    return chunks
