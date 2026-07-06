from __future__ import annotations

import logging


def test_performance_log_includes_request_id_and_structured_fields(caplog):
    from src.logging_config import log_performance, rag_request_context

    caplog.set_level(logging.INFO, logger="rag.performance")

    with rag_request_context("req-123"):
        log_performance(
            "retrieval_finished",
            elapsed_ms=12.345,
            documents=4,
        )

    assert "event=retrieval_finished" in caplog.text
    assert "request_id=req-123" in caplog.text
    assert "elapsed_ms=12.3" in caplog.text
    assert "documents=4" in caplog.text


def test_performance_log_accepts_explicit_request_id(caplog):
    from src.logging_config import log_performance

    caplog.set_level(logging.INFO, logger="rag.performance")

    log_performance(
        "rag_first_token",
        request_id="req-explicit",
        ttft_ms=800.0,
    )

    assert "request_id=req-explicit" in caplog.text
    assert "request_id=-" not in caplog.text
