from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings

from src.adapters.dashscope.embedding import TimedEmbeddings
from src.logging_config import rag_request_context


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text))] for text in texts]

    def embed_query(self, text):
        return [float(len(text))]


def test_timed_embeddings_logs_query_embedding_latency(caplog):
    clock_values = iter((1.0, 1.123))
    embeddings = TimedEmbeddings(
        base=FakeEmbeddings(),
        model_name="demo-embedding",
        clock=lambda: next(clock_values),
    )
    caplog.set_level(logging.INFO, logger="rag.performance")

    with rag_request_context("req-embed"):
        vector = embeddings.embed_query("时间管理是什么？")

    assert vector == [8.0]
    assert "event=query_embedding_finished" in caplog.text
    assert "request_id=req-embed" in caplog.text
    assert "model=demo-embedding" in caplog.text
    assert "text_chars=8" in caplog.text
    assert "embedding_ms=123.0" in caplog.text


def test_timed_embeddings_logs_document_embedding_latency(caplog):
    clock_values = iter((2.0, 2.5))
    embeddings = TimedEmbeddings(
        base=FakeEmbeddings(),
        model_name="demo-embedding",
        clock=lambda: next(clock_values),
    )
    caplog.set_level(logging.INFO, logger="rag.performance")

    vectors = embeddings.embed_documents(["时间", "管理"])

    assert vectors == [[2.0], [2.0]]
    assert "event=documents_embedding_finished" in caplog.text
    assert "model=demo-embedding" in caplog.text
    assert "texts=2" in caplog.text
    assert "total_chars=4" in caplog.text
    assert "embedding_ms=500.0" in caplog.text
