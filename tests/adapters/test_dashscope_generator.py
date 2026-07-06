from types import SimpleNamespace
from typing import Any

import pytest

from src.adapters.dashscope.answer_generator import DashScopeAnswerGenerator
from src.domain.observability import GeneratedText
from src.domain.retrieval import RetrievedChunk


class FakeChatModel:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    def invoke(self, messages: list[Any]) -> SimpleNamespace:
        self.messages = messages
        return SimpleNamespace(
            content="应该先识别并安排高价值工作。",
            usage_metadata={
                "input_tokens": 66,
                "output_tokens": 14,
                "total_tokens": 80,
            },
        )


def test_dashscope_generator_builds_grounded_prompt_from_domain_chunks(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "src.adapters.dashscope.answer_generator.settings",
        SimpleNamespace(
            chat_model="qwen-test",
            langfuse_input_cost_per_1k=0.002,
            langfuse_output_cost_per_1k=0.004,
        ),
    )
    model = FakeChatModel()
    generator = DashScopeAnswerGenerator(model=model)
    chunks = (
        RetrievedChunk(
            chunk_id="chunk-1",
            document_id="时间管理.docx",
            content="时间管理应该优先安排高价值工作。",
            metadata={"file_name": "时间管理.docx", "chunk_index": 0},
        ),
    )

    result = generator.generate(
        question="时间管理首先应该做什么？",
        chunks=chunks,
    )

    assert isinstance(result, GeneratedText)
    assert result.text == "应该先识别并安排高价值工作。"
    assert result.generation.node_id == "generate"
    assert result.generation.name == "generate_answer"
    assert result.generation.output == "应该先识别并安排高价值工作。"
    assert result.generation.usage is not None
    assert result.generation.usage.input_tokens == 66
    assert result.generation.cost_details is not None
    assert result.generation.cost_details["total"] == pytest.approx(0.000188)
    assert "只根据用户提供的检索上下文" in model.messages[0].content
    assert "时间管理首先应该做什么？" in model.messages[1].content
    assert "时间管理应该优先安排高价值工作。" in model.messages[1].content
    assert "时间管理.docx" in model.messages[1].content
