from __future__ import annotations

from collections.abc import Callable
from time import perf_counter

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from src.config import require_dashscope_api_key, settings
from src.logging_config import log_performance


class TimedEmbeddings(Embeddings):
    """给 Embedding 调用增加耗时日志，不改变底层向量模型行为。"""

    def __init__(
        self,
        *,
        base: Embeddings,
        model_name: str,
        clock: Callable[[], float] = perf_counter,
    ):
        self._base = base
        self._model_name = model_name
        self._clock = clock

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        started_at = self._clock()
        vectors = self._base.embed_documents(texts)
        log_performance(
            "documents_embedding_finished",
            model=self._model_name,
            texts=len(texts),
            total_chars=sum(len(text) for text in texts),
            embedding_ms=(self._clock() - started_at) * 1000,
        )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        started_at = self._clock()
        vector = self._base.embed_query(text)
        log_performance(
            "query_embedding_finished",
            model=self._model_name,
            text_chars=len(text),
            embedding_ms=(self._clock() - started_at) * 1000,
        )
        return vector


def create_embeddings() -> Embeddings:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=require_dashscope_api_key(),
        base_url=settings.dashscope_base_url,
        chunk_size=10,
        check_embedding_ctx_length=False,
        max_retries=3,
    )
    return TimedEmbeddings(
        base=embeddings,
        model_name=settings.embedding_model,
    )
