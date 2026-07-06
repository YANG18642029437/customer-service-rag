from pathlib import Path

import pytest


def test_default_settings_point_to_method_directories():
    from src.config import settings

    assert settings.method_dir == Path(__file__).resolve().parents[1]
    assert settings.source_dir == settings.method_dir / "source"
    assert settings.chroma_dir == settings.method_dir / "data"
    assert settings.retrieval_backend == "legacy"
    assert (
        settings.llamaindex_collection_name
        == "customer-service-rag-llamaindex"
    )
    assert settings.llamaindex_docstore_path == (
        settings.method_dir / "data" / "llamaindex-docstore.json"
    )
    assert settings.embedding_model == "text-embedding-v4"
    assert settings.chat_model == "qwen3.7-plus"
    assert settings.hybrid_enabled is True
    assert settings.bm25_candidate_k == 8
    assert settings.hybrid_candidate_k == 12
    assert settings.rerank_enabled is True
    assert settings.rerank_model == "qwen3-rerank"
    assert settings.rerank_candidate_k == 8
    assert settings.key_point_similarity_threshold == 0.65
    assert settings.key_point_text_coverage_threshold == 0.75
    assert settings.langfuse_enabled is False
    assert settings.langfuse_base_url == "http://localhost:3000"
    assert settings.langfuse_sample_rate == 1.0
    assert settings.langfuse_redact_inputs is True
    assert settings.langfuse_input_cost_per_1k == 0.0
    assert settings.langfuse_output_cost_per_1k == 0.0
    assert settings.ragas_enabled is False
    assert settings.ragas_metrics == (
        "faithfulness",
        "response_relevancy",
        "context_precision",
        "context_recall",
    )
    assert settings.ragas_batch_size == 4
    assert settings.ragas_timeout_seconds == 120.0


def test_observability_settings_can_be_configured_from_environment(monkeypatch):
    import importlib
    import src.config as config

    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://langfuse.example.test")
    monkeypatch.setenv("LANGFUSE_SAMPLE_RATE", "0.25")
    monkeypatch.setenv("LANGFUSE_REDACT_INPUTS", "false")
    monkeypatch.setenv("LANGFUSE_INPUT_COST_PER_1K", "0.002")
    monkeypatch.setenv("LANGFUSE_OUTPUT_COST_PER_1K", "0.004")
    monkeypatch.setenv("RAGAS_ENABLED", "1")
    monkeypatch.setenv(
        "RAGAS_METRICS",
        "faithfulness, answer_correctness, faithfulness",
    )
    monkeypatch.setenv("RAGAS_BATCH_SIZE", "8")
    monkeypatch.setenv("RAGAS_TIMEOUT_SECONDS", "45.5")

    reloaded = importlib.reload(config)

    assert reloaded.settings.langfuse_enabled is True
    assert (
        reloaded.settings.langfuse_base_url
        == "https://langfuse.example.test"
    )
    assert reloaded.settings.langfuse_sample_rate == 0.25
    assert reloaded.settings.langfuse_redact_inputs is False
    assert reloaded.settings.langfuse_input_cost_per_1k == 0.002
    assert reloaded.settings.langfuse_output_cost_per_1k == 0.004
    assert reloaded.settings.ragas_enabled is True
    assert reloaded.settings.ragas_metrics == (
        "faithfulness",
        "answer_correctness",
    )
    assert reloaded.settings.ragas_batch_size == 8
    assert reloaded.settings.ragas_timeout_seconds == 45.5


def test_require_dashscope_api_key_rejects_missing_value(monkeypatch):
    from src.config import require_dashscope_api_key

    monkeypatch.setenv("DASHSCOPE_API_KEY", "")

    with pytest.raises(
        RuntimeError,
        match="DASHSCOPE_API_KEY",
    ):
        require_dashscope_api_key()


def test_require_dashscope_api_key_returns_configured_value(monkeypatch):
    from src.config import require_dashscope_api_key

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")

    assert require_dashscope_api_key() == "test-key"
