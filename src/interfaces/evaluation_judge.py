from __future__ import annotations

from typing import Protocol, runtime_checkable

from src.domain.evaluation import EvaluationItem, JudgeAssessment
from src.domain.retrieval import RetrievedChunk


@runtime_checkable
class EvaluationJudge(Protocol):
    """对 RAG 回答和检索上下文进行模型辅助评估。"""

    def evaluate(
        self,
        *,
        item: EvaluationItem,
        answer: str,
        documents: tuple[RetrievedChunk, ...],
    ) -> JudgeAssessment: ...
