from __future__ import annotations


def test_chat_model_enables_provider_streaming(monkeypatch):
    from src.adapters.dashscope.answer_generator import create_chat_model

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")

    model = create_chat_model()

    assert model.streaming is True
    assert model.extra_body == {"enable_thinking": False}
