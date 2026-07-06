from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import docx2txt
from llama_index.core import Document

from src.adapters.excel_reader import read_xlsx_content


SUPPORTED_SUFFIXES = {".md", ".docx", ".xlsx"}


def load_documents(source_dir: Path | str) -> list[Document]:
    """读取 Markdown/DOCX/XLSX，并为每个来源生成稳定 ID 与内容哈希。"""

    source_path = Path(source_dir)
    if not source_path.is_dir():
        raise ValueError(f"知识库目录不存在：{source_path}")

    documents: list[Document] = []
    for path in sorted(source_path.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        content = _read_content(path)
        if not content.strip():
            continue
        relative_path = path.relative_to(source_path).as_posix()
        document_id = sha256(relative_path.encode("utf-8")).hexdigest()[:24]
        documents.append(
            Document(
                text=content,
                id_=document_id,
                metadata={
                    "document_id": document_id,
                    "source": str(path.resolve()),
                    "file_name": path.name,
                    "file_type": path.suffix.lower().lstrip("."),
                    "relative_path": relative_path,
                    "source_hash": sha256(
                        content.encode("utf-8")
                    ).hexdigest(),
                },
            )
        )

    if not documents:
        raise ValueError(
            f"在 {source_path} 中未找到可读取的 Markdown、DOCX 或 XLSX 文档。"
        )
    return documents


def _read_content(path: Path) -> str:
    if path.suffix.lower() == ".md":
        return path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".docx":
        return str(docx2txt.process(str(path)))
    return read_xlsx_content(path)
