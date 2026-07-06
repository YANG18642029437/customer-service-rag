from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from src.domain.evaluation import EvaluationItem
from src.domain.retrieval import RetrievedChunk


@dataclass(frozen=True)
class ContextEvidenceAssessment:
    """某个召回片段与人工证据的匹配结果。"""

    relevant: bool
    matched_evidence_indexes: tuple[int, ...]
    reason: str


@dataclass(frozen=True)
class EvidenceAssessment:
    """某条人工证据是否被召回，以及首次出现在哪个片段。"""

    matched: bool
    context_index: int | None
    reason: str


@dataclass(frozen=True)
class RetrievalAssessment:
    """检索评估的完整中间结果。

    context_relevance 从“召回片段”视角回答哪些结果有用，用于 Precision、MRR、
    AP、NDCG；evidence_coverage 从“人工证据”视角回答标准证据找回了多少，
    用于 Recall。两者分开，可以避免多个重叠切片命中同一证据时虚增召回率。
    """

    context_relevance: tuple[bool, ...]
    evidence_coverage: tuple[bool, ...]
    contexts: tuple[ContextEvidenceAssessment, ...]
    evidence: tuple[EvidenceAssessment, ...]


def normalize_for_matching(text: str) -> str:
    """归一化文本以进行稳定的原文证据匹配。

    NFKC 统一全角/半角，casefold 统一大小写，再去掉标点和空白。该算法仍要求
    字符内容及顺序一致，不进行语义猜测，因此同一份数据重复运行结果稳定。
    """

    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _document_source(document: Document | RetrievedChunk) -> str:
    file_name = document.metadata.get("file_name")
    if file_name:
        return Path(str(file_name)).name
    return Path(str(document.metadata.get("source", ""))).name


def _document_content(document: Document | RetrievedChunk) -> str:
    if isinstance(document, RetrievedChunk):
        return document.content
    return document.page_content


def evaluate_retrieval(
    *,
    item: EvaluationItem,
    documents: Sequence[Document | RetrievedChunk],
) -> RetrievalAssessment:
    """使用人工原文证据评估一次 Top-K 检索。

    命中条件是文件名一致，并且标准 quote 出现在召回片段中。文件名限制可防止
    跨文档误命中；字符归一化则允许换行、空格和常见标点存在差异。
    """

    # 预先归一化所有片段，避免每条证据重复处理同一段文本。
    # 标点符号，大小写去除等等
    normalized_documents = [
        (
            normalize_for_matching(_document_source(document)),
            normalize_for_matching(_document_content(document)),
        )
        for document in documents
    ]

    normalized_evidence = [
        (
            normalize_for_matching(evidence.source),
            normalize_for_matching(evidence.quote),
        )
        for evidence in item.relevant_evidence
    ]

    # 匹配矩阵是这个函数的核心中间结构：
    # 行 = 人工证据，列 = 召回上下文，值 = 这条证据是否命中这个上下文。
    match_matrix: list[list[bool]] = []
    for expected_source, expected_quote in normalized_evidence:
        row: list[bool] = []
        for source, content in normalized_documents:
            matched = source == expected_source and expected_quote in content
            row.append(matched)
        match_matrix.append(row)

    evidence_results = []
    evidence_match_pairs = zip(
        item.relevant_evidence,
        match_matrix,
        strict=True,
    )

    for evidence_index, pair in enumerate(evidence_match_pairs, start=1):
        evidence, matched_contexts = pair

        # 获取命中证据的索引
        matched_context_indexes = tuple(
            context_index
            for context_index, matched in enumerate(
                matched_contexts,
                start=1,
            )
            if matched
        )


        # 获取第一个索引
        first_context_index = (
            matched_context_indexes[0]
            if matched_context_indexes
            else None
        )

        if first_context_index is None:
            reason = (
                f"未在检索结果中找到证据 {evidence_index}："
                f"{evidence.quote}"
            )
        else:
            reason = (
                f"证据 {evidence_index} 命中上下文 "
                f"{first_context_index}。"
            )
        evidence_results.append(
            EvidenceAssessment(
                matched=first_context_index is not None,
                context_index=first_context_index,
                reason=reason,
            )
        )

    # 从召回片段视角生成相关性标签，供排序类指标使用。
    context_results = []
    for context_index in range(1, len(documents) + 1):
        matched_indexes = tuple(
            evidence_index
            for evidence_index, matched_contexts in enumerate(
                match_matrix,
                start=1,
            )
            if matched_contexts[context_index - 1]
        )
        if matched_indexes:
            joined = "、".join(str(index) for index in matched_indexes)
            reason = f"包含人工证据 {joined}。"
        else:
            reason = "未包含该问题标注的人工证据原文。"
        context_results.append(
            ContextEvidenceAssessment(
                relevant=bool(matched_indexes),
                matched_evidence_indexes=matched_indexes,
                reason=reason,
            )
        )

    return RetrievalAssessment(
        context_relevance=tuple(
            context.relevant for context in context_results
        ),
        # 从标准证据视角生成覆盖标签，供 Context Recall 使用。
        evidence_coverage=tuple(
            evidence.matched for evidence in evidence_results
        ),
        contexts=tuple(context_results),
        evidence=tuple(evidence_results),
    )
