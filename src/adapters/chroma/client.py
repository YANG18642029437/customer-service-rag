from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb import ClientAPI


def create_chroma_client(persist_directory: Path | str) -> ClientAPI:
    """创建本地持久化 Chroma client。"""

    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_directory))
