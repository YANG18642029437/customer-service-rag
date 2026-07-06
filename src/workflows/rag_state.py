from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from src.domain.answer import WorkflowTraceStep
from src.domain.observability import LLMGenerationTrace
from src.domain.retrieval import RetrievedChunk


class RAGState(TypedDict, total=False):
    """RAG 节点之间共享的最小状态。"""

    question: str
    rewritten_questions: tuple[str, ...]
    chunks: tuple[RetrievedChunk, ...]
    answer: str
    workflow_trace: Annotated[tuple[WorkflowTraceStep, ...], operator.add]
    generation_traces: Annotated[tuple[LLMGenerationTrace, ...], operator.add]
