from __future__ import annotations

from time import perf_counter
from typing import Any

from src.adapters.chroma.collection import load_documents_from_store
from src.adapters.dashscope.reranker import RerankingRetriever, create_reranker
from src.adapters.legacy.hybrid_retriever import BM25Retriever, HybridRetriever
from src.adapters.legacy.retriever import LegacyRetrieverAdapter
from src.config import settings
from src.logging_config import log_performance


def create_legacy_retriever(
    store: Any,
    *,
    with_reranker: bool = settings.rerank_enabled,
    with_hybrid: bool = settings.hybrid_enabled,
    candidate_k: int | None = None,
) -> LegacyRetrieverAdapter:
    """组装现有向量、BM25、RRF 和百炼重排检索链路。"""

    started_at = perf_counter()
    bm25_build_ms = 0.0
    corpus_documents = 0
    requested_candidate_k = candidate_k
    vector_candidate_k = candidate_k or (
        max(settings.retrieval_k, settings.rerank_candidate_k)
        if with_reranker
        else settings.retrieval_k
    )
    if with_hybrid:
        vector_candidate_k = max(vector_candidate_k, settings.bm25_candidate_k)

    base_retriever = store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": vector_candidate_k},
    )
    candidate_retriever = base_retriever
    if with_hybrid:
        bm25_started_at = perf_counter()
        documents = load_documents_from_store(store)
        bm25_retriever = BM25Retriever(
            documents=documents,
            k=settings.bm25_candidate_k,
        )
        bm25_build_ms = (perf_counter() - bm25_started_at) * 1000
        corpus_documents = len(documents)
        candidate_retriever = HybridRetriever(
            vector_retriever=base_retriever,
            bm25_retriever=bm25_retriever,
            k=(
                requested_candidate_k
                or (
                    settings.hybrid_candidate_k
                    if with_reranker
                    else settings.retrieval_k
                )
            ),
        )

    retriever = candidate_retriever
    if with_reranker:
        retriever = RerankingRetriever(
            base_retriever=candidate_retriever,
            reranker=create_reranker(),
            top_k=settings.retrieval_k,
        )

    log_performance(
        "retriever_built",
        total_ms=(perf_counter() - started_at) * 1000,
        bm25_build_ms=bm25_build_ms,
        corpus_documents=corpus_documents,
        hybrid=with_hybrid,
        reranker=with_reranker,
        candidate_k=vector_candidate_k,
    )
    return LegacyRetrieverAdapter(base_retriever=retriever)
