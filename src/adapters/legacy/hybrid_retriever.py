from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

import jieba
from langchain_core.documents import Document

from src.config import settings
from src.logging_config import log_performance


TOKEN_PATTERN = re.compile(r"[\u3400-\u9fffA-Za-z0-9]+")
FALLBACK_TOKEN_PATTERN = re.compile(r"[\u3400-\u9fff]|[A-Za-z0-9]+")
TIME_ROI_PATTERN = re.compile(r"时间\s*ROI", re.IGNORECASE)
DOMAIN_TERMS = (
    "时间管理",
    "时间ROI",
    "时间roi",
    "四象限",
    "目标管理",
    "注意力管理",
    "高价值工作",
    "低价值工作",
    "重要紧急",
    "重要不紧急",
    "番茄工作法",
    "日计划",
    "周计划",
    "月计划",
    "复盘",
)
_JIEBA_CONFIGURED = False


def _configure_jieba() -> None:
    global _JIEBA_CONFIGURED
    if _JIEBA_CONFIGURED:
        return

    jieba.setLogLevel(logging.WARNING)
    for term in DOMAIN_TERMS:
        jieba.add_word(term, freq=200000)
    _JIEBA_CONFIGURED = True


def _normalize_text_for_bm25(text: str) -> str:
    return TIME_ROI_PATTERN.sub("时间ROI", text)


def tokenize_for_bm25(text: str) -> tuple[str, ...]:
    """使用 jieba、领域词和单字兜底生成 BM25 token。"""

    _configure_jieba()
    normalized_text = _normalize_text_for_bm25(text)
    tokens: list[str] = []
    for raw_token in jieba.cut(normalized_text, HMM=False):
        token = raw_token.strip().casefold()
        if not token or not TOKEN_PATTERN.fullmatch(token):
            continue
        tokens.append(token)

    seen_tokens = set(tokens)
    for raw_token in FALLBACK_TOKEN_PATTERN.findall(normalized_text):
        token = raw_token.casefold()
        if token in seen_tokens:
            continue
        tokens.append(token)
        seen_tokens.add(token)
    return tuple(tokens)


def _document_key(document: Document) -> tuple[str, str, str]:
    metadata = document.metadata
    source = str(
        metadata.get("source")
        or metadata.get("file_name")
        or metadata.get("chroma_id")
        or ""
    )
    return (source, str(metadata.get("chunk_index", "")), document.page_content)


@dataclass(frozen=True)
class BM25Parameters:
    k1: float = 1.5
    b: float = 0.75


class BM25Index:
    """基于内存的 BM25 索引。"""

    def __init__(
        self,
        *,
        documents: list[Document],
        parameters: BM25Parameters = BM25Parameters(),
    ):
        self._documents = tuple(documents)
        self._parameters = parameters
        self._document_tokens = [
            tokenize_for_bm25(document.page_content)
            for document in self._documents
        ]
        self._term_frequencies = [
            Counter(tokens) for tokens in self._document_tokens
        ]
        self._document_lengths = [len(tokens) for tokens in self._document_tokens]
        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        self._idf = self._calculate_idf()

    def search(self, query: str, *, k: int) -> list[Document]:
        if k <= 0 or not self._documents:
            return []

        query_tokens = set(tokenize_for_bm25(query))
        if not query_tokens:
            return []

        scored_documents: list[tuple[float, int, Document]] = []
        for index, document in enumerate(self._documents):
            score = self._score(query_tokens, index)
            if score <= 0:
                continue
            metadata = dict(document.metadata)
            metadata["bm25_score"] = score
            scored_documents.append(
                (
                    score,
                    index,
                    Document(
                        page_content=document.page_content,
                        metadata=metadata,
                    ),
                )
            )

        scored_documents.sort(key=lambda item: (-item[0], item[1]))
        return [document for _score, _index, document in scored_documents[:k]]

    def _calculate_idf(self) -> dict[str, float]:
        document_count = len(self._documents)
        document_frequencies: Counter[str] = Counter()
        for tokens in self._document_tokens:
            document_frequencies.update(set(tokens))

        return {
            token: math.log(
                1
                + (document_count - frequency + 0.5)
                / (frequency + 0.5)
            )
            for token, frequency in document_frequencies.items()
        }

    def _score(self, query_tokens: set[str], document_index: int) -> float:
        term_frequency = self._term_frequencies[document_index]
        document_length = self._document_lengths[document_index]
        if document_length == 0 or self._average_document_length == 0:
            return 0.0

        score = 0.0
        for token in query_tokens:
            frequency = term_frequency.get(token, 0)
            if frequency == 0:
                continue
            denominator = frequency + self._parameters.k1 * (
                1
                - self._parameters.b
                + self._parameters.b
                * document_length
                / self._average_document_length
            )
            score += (
                self._idf.get(token, 0.0)
                * frequency
                * (self._parameters.k1 + 1)
                / denominator
            )
        return score


class BM25Retriever:
    def __init__(self, *, documents: list[Document], k: int):
        self._index = BM25Index(documents=documents)
        self._k = k

    def invoke(self, query: str) -> list[Document]:
        return self._index.search(query, k=self._k)


class HybridRetriever:
    """使用 RRF 合并向量检索和 BM25 检索结果。"""

    def __init__(
        self,
        *,
        vector_retriever: Any,
        bm25_retriever: BM25Retriever,
        k: int,
        rrf_k: int = settings.hybrid_rrf_k,
        clock: Callable[[], float] = perf_counter,
    ):
        self._vector_retriever = vector_retriever
        self._bm25_retriever = bm25_retriever
        self._k = k
        self._rrf_k = rrf_k
        self._clock = clock

    def invoke(self, query: str) -> list[Document]:
        started_at = self._clock()
        vector_documents = list(self._vector_retriever.invoke(query))
        vector_finished_at = self._clock()
        bm25_documents = list(self._bm25_retriever.invoke(query))
        bm25_finished_at = self._clock()
        merged_documents = self._merge_with_rrf(
            vector_documents=vector_documents,
            bm25_documents=bm25_documents,
        )
        finished_at = self._clock()
        log_performance(
            "hybrid_retrieval_finished",
            vector_ms=_milliseconds(vector_finished_at - started_at),
            bm25_ms=_milliseconds(bm25_finished_at - vector_finished_at),
            merge_ms=_milliseconds(finished_at - bm25_finished_at),
            total_ms=_milliseconds(finished_at - started_at),
            vector_documents=len(vector_documents),
            bm25_documents=len(bm25_documents),
            merged_documents=len(merged_documents),
        )
        return merged_documents

    def _merge_with_rrf(
        self,
        *,
        vector_documents: list[Document],
        bm25_documents: list[Document],
    ) -> list[Document]:
        merged: dict[tuple[str, str, str], tuple[float, Document]] = {}
        self._add_ranked_documents(
            merged, documents=vector_documents, source_name="vector"
        )
        self._add_ranked_documents(
            merged, documents=bm25_documents, source_name="bm25"
        )
        ranked = sorted(
            merged.values(),
            key=lambda item: (
                -item[0],
                str(item[1].metadata.get("source", "")),
                int(item[1].metadata.get("chunk_index", 0)),
            ),
        )
        return [document for _score, document in ranked[: self._k]]

    def _add_ranked_documents(
        self,
        merged: dict[tuple[str, str, str], tuple[float, Document]],
        *,
        documents: list[Document],
        source_name: str,
    ) -> None:
        for rank, document in enumerate(documents, start=1):
            key = _document_key(document)
            score_increment = 1 / (self._rrf_k + rank)
            previous_score, previous_document = merged.get(key, (0.0, document))
            metadata = dict(previous_document.metadata)
            sources = set(metadata.get("retrieval_sources", ()))
            sources.add(source_name)
            metadata["retrieval_sources"] = tuple(sorted(sources))
            metadata[f"{source_name}_rank"] = rank
            merged[key] = (
                previous_score + score_increment,
                Document(
                    page_content=previous_document.page_content,
                    metadata=metadata,
                ),
            )


def _milliseconds(seconds: float) -> float:
    return seconds * 1000
