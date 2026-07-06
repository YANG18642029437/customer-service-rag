from types import SimpleNamespace
from typing import Any

import pytest

from src.adapters.dashscope.question_rewriter import (
    DashScopeQuestionRewriter,
    parse_rewritten_questions,
)
from src.domain.observability import RewrittenQuestions


class FakeChatModel:
    def __init__(self, content: str) -> None:
        self.content = content
        self.messages: list[Any] = []

    def invoke(self, messages: list[Any]) -> SimpleNamespace:
        self.messages = messages
        return SimpleNamespace(
            content=self.content,
            usage_metadata={
                "input_tokens": 40,
                "output_tokens": 12,
                "total_tokens": 52,
            },
        )


def test_parse_rewritten_questions_accepts_json_code_blocks() -> None:
    content = """```json
["退货怎么申请？", "商品不满意如何退回？", "售后退货流程是什么？"]
```"""

    assert parse_rewritten_questions(content) == (
        "退货怎么申请？",
        "商品不满意如何退回？",
        "售后退货流程是什么？",
    )


def test_parse_rewritten_questions_falls_back_to_numbered_lines() -> None:
    content = """
1. 签收后发现破损怎么办？
2、商品收货破损如何处理？
- 物流破损售后规则是什么？
"""

    assert parse_rewritten_questions(content) == (
        "签收后发现破损怎么办？",
        "商品收货破损如何处理？",
        "物流破损售后规则是什么？",
    )


def test_dashscope_question_rewriter_builds_rewrite_prompt(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.adapters.dashscope.question_rewriter.settings",
        SimpleNamespace(
            langfuse_input_cost_per_1k=0.002,
            langfuse_output_cost_per_1k=0.004,
        ),
    )
    model = FakeChatModel('["账号被盗怎么处理？", "账户安全问题怎么办？"]')
    rewriter = DashScopeQuestionRewriter(model=model, variant_count=2)

    result = rewriter.rewrite("账号异常登录怎么办？")

    assert isinstance(result, RewrittenQuestions)
    assert result.queries == ("账号被盗怎么处理？", "账户安全问题怎么办？")
    assert result.generation.node_id == "rewrite_question"
    assert result.generation.name == "rewrite_question"
    assert result.generation.output == [
        "账号被盗怎么处理？",
        "账户安全问题怎么办？",
    ]
    assert result.generation.usage is not None
    assert result.generation.usage.input_tokens == 40
    assert result.generation.cost_details is not None
    assert result.generation.cost_details["total"] == pytest.approx(0.000128)
    assert "改写用户问题" in model.messages[0].content
    assert "账号异常登录怎么办？" in model.messages[1].content
