from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """脱离 LangChain 和 LlamaIndex 类型的一条检索结果。"""

    chunk_id: str
    document_id: str
    content: str
    metadata: Mapping[str, Any]
    score: float | None = None
