from __future__ import annotations

import json
from time import perf_counter
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langchain_core.documents import Document

from src.config import require_dashscope_api_key, settings
from src.domain.retrieval import RetrievedChunk
from src.logging_config import log_performance


UrlOpen = Callable[..., Any]


class DashScopeReranker:
    """使用百炼 qwen3-rerank 对候选文档重新排序。"""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = settings.rerank_model,
        endpoint: str = settings.dashscope_rerank_url,
        instruction: str = settings.rerank_instruction,
        timeout_seconds: float = settings.rerank_timeout_seconds,
        opener: UrlOpen = urlopen,
    ):
        self._api_key = api_key
        self._model = model
        self._endpoint = endpoint
        self._instruction = instruction
        self._timeout_seconds = timeout_seconds
        self._opener = opener

    def rerank(
        self,
        *,
        query: str,
        documents: list[Document],
        top_n: int,
    ) -> list[Document]:
        if not documents or top_n <= 0:
            return []

        target_count = min(top_n, len(documents))
        payload = {
            "model": self._model,
            "query": query,
            "documents": [document.page_content for document in documents],
            "top_n": target_count,
            "instruct": self._instruction,
        }
        request = Request(
            self._endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with self._opener(request, timeout=self._timeout_seconds) as response:
                response_payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"百炼 rerank 请求失败：HTTP {exc.code}，{body}"
            ) from exc
        except URLError as exc:
            raise RuntimeError(f"百炼 rerank 请求失败：{exc}") from exc

        return self._documents_from_response(
            documents, response_payload, target_count
        )

    def _documents_from_response(
        self,
        documents: list[Document],
        response_payload: dict[str, Any],
        target_count: int,
    ) -> list[Document]:
        results = response_payload.get("results")
        if results is None:
            results = response_payload.get("output", {}).get("results")
        if not isinstance(results, list):
            raise RuntimeError("百炼 rerank 响应中缺少 results 列表。")

        reranked: list[Document] = []
        seen_indexes: set[int] = set()
        for item in results:
            if not isinstance(item, dict):
                continue
            index = item.get("index")
            if not isinstance(index, int):
                continue
            if index < 0 or index >= len(documents) or index in seen_indexes:
                continue

            score = item.get("relevance_score", item.get("score"))
            metadata = dict(documents[index].metadata)
            if isinstance(score, (int, float)):
                metadata["rerank_score"] = float(score)
            metadata["rerank_model"] = self._model
            reranked.append(
                Document(
                    page_content=documents[index].page_content,
                    metadata=metadata,
                )
            )
            seen_indexes.add(index)
            if len(reranked) >= target_count:
                return reranked

        for index, document in enumerate(documents):
            if index in seen_indexes:
                continue
            metadata = dict(document.metadata)
            metadata["rerank_model"] = self._model
            reranked.append(
                Document(page_content=document.page_content, metadata=metadata)
            )
            if len(reranked) >= target_count:
                break
        return reranked


class RerankingRetriever:
    def __init__(
        self,
        *,
        base_retriever: Any,
        reranker: DashScopeReranker,
        top_k: int,
        clock: Callable[[], float] = perf_counter,
    ):
        self._base_retriever = base_retriever
        self._reranker = reranker
        self._top_k = top_k
        self._clock = clock

    def invoke(self, query: str) -> list[Document]:
        started_at = self._clock()
        candidates = list(self._base_retriever.invoke(query))
        candidates_finished_at = self._clock()
        reranked_candidates = self._reranker.rerank(
            query=query,
            documents=candidates,
            top_n=len(candidates),
        )
        finished_at = self._clock()
        results = reranked_candidates[: self._top_k]
        log_performance(
            "reranking_retrieval_finished",
            candidate_retrieval_ms=(candidates_finished_at - started_at) * 1000,
            rerank_ms=(finished_at - candidates_finished_at) * 1000,
            total_ms=(finished_at - started_at) * 1000,
            candidates=len(candidates),
            results=len(results),
        )
        return results


class DashScopeChunkReranker:
    """把百炼文档重排能力适配为项目内部 RetrievedChunk 重排接口。"""

    def __init__(self, *, reranker: DashScopeReranker):
        self._reranker = reranker

    def rerank(
        self,
        *,
        query: str,
        chunks: tuple[RetrievedChunk, ...],
        top_n: int,
    ) -> tuple[RetrievedChunk, ...]:
        if not chunks or top_n <= 0:
            return ()

        documents = [_chunk_to_document(chunk) for chunk in chunks]
        reranked_documents = self._reranker.rerank(
            query=query,
            documents=documents,
            top_n=min(top_n, len(documents)),
        )
        return tuple(_document_to_chunk(document) for document in reranked_documents)


def create_reranker() -> DashScopeReranker:
    return DashScopeReranker(api_key=require_dashscope_api_key())


def create_chunk_reranker() -> DashScopeChunkReranker:
    return DashScopeChunkReranker(reranker=create_reranker())


def _chunk_to_document(chunk: RetrievedChunk) -> Document:
    metadata = dict(chunk.metadata)
    metadata["chunk_id"] = chunk.chunk_id
    metadata["document_id"] = chunk.document_id
    if chunk.score is not None:
        metadata["retrieval_score"] = chunk.score
    return Document(page_content=chunk.content, metadata=metadata)


def _document_to_chunk(document: Document) -> RetrievedChunk:
    metadata = dict(document.metadata)
    chunk_id = str(metadata.get("chunk_id") or metadata.get("chroma_id") or "")
    document_id = str(
        metadata.get("document_id")
        or metadata.get("source")
        or metadata.get("file_name")
        or "unknown-document"
    )
    score = metadata.get("rerank_score")
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        content=document.page_content,
        metadata=metadata,
        score=float(score) if isinstance(score, (int, float)) else None,
    )
