from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IndexBuildResult:
    """一次知识库索引构建的统计结果。"""

    document_count: int
    chunk_count: int
