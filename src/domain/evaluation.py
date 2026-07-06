from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    """人工从知识库原文中摘取的一条标准证据。"""

    source: str
    quote: str


@dataclass(frozen=True, slots=True)
class EvaluationItem:
    """一条人工标注的 RAG 评估样本。"""

    id: str
    question: str
    reference_answer: str
    key_points: tuple[str, ...]
    relevant_evidence: tuple[EvidenceReference, ...]
    difficulty: str
    question_type: str
    eval_focus: str


@dataclass(frozen=True, slots=True)
class EvaluationDataset:
    """评估数据集及其描述信息。"""

    dataset_name: str
    source_document: str
    language: str
    description: str
    evaluation_dimensions: tuple[str, ...]
    items: tuple[EvaluationItem, ...]


@dataclass(frozen=True, slots=True)
class JudgeAssessment:
    """模型评审输出的框架无关领域结果。"""

    context_relevance: tuple[bool, ...]
    key_point_coverage: tuple[bool, ...]
    correctness: float
    faithfulness: float
    answer_relevancy: float
    overall_reason: str
    context_reasons: tuple[str, ...]
    key_point_reasons: tuple[str, ...]
