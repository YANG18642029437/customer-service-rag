from __future__ import annotations

from types import SimpleNamespace

from src.domain.observability import (
    LLMTokenUsage,
    calculate_cost_details,
    estimate_usage,
    usage_from_langchain_message,
)


def test_token_usage_maps_to_langfuse_usage_details() -> None:
    usage = LLMTokenUsage(
        input_tokens=12,
        output_tokens=5,
        total_tokens=17,
        source="provider",
    )

    assert usage.to_langfuse_usage_details() == {
        "input": 12,
        "output": 5,
        "total": 17,
    }


def test_usage_from_langchain_message_reads_usage_metadata() -> None:
    message = SimpleNamespace(
        usage_metadata={
            "input_tokens": 9,
            "output_tokens": 4,
            "total_tokens": 13,
        }
    )

    usage = usage_from_langchain_message(message)

    assert usage == LLMTokenUsage(
        input_tokens=9,
        output_tokens=4,
        total_tokens=13,
        source="provider",
    )


def test_usage_from_langchain_message_reads_response_metadata() -> None:
    message = SimpleNamespace(
        response_metadata={
            "token_usage": {
                "prompt_tokens": 20,
                "completion_tokens": 7,
                "total_tokens": 27,
            }
        }
    )

    usage = usage_from_langchain_message(message)

    assert usage == LLMTokenUsage(
        input_tokens=20,
        output_tokens=7,
        total_tokens=27,
        source="provider",
    )


def test_estimate_usage_marks_usage_as_estimated() -> None:
    usage = estimate_usage(
        input_text="0123456789",
        output_text="abcd",
    )

    assert usage.input_tokens >= 1
    assert usage.output_tokens >= 1
    assert usage.total_tokens == usage.input_tokens + usage.output_tokens
    assert usage.source == "estimated"


def test_calculate_cost_details_uses_configured_per_1k_rates() -> None:
    usage = LLMTokenUsage(
        input_tokens=1_000,
        output_tokens=500,
        total_tokens=1_500,
    )

    assert calculate_cost_details(
        usage,
        input_cost_per_1k=0.002,
        output_cost_per_1k=0.004,
    ) == {
        "input": 0.002,
        "output": 0.002,
        "total": 0.004,
    }


def test_calculate_cost_details_returns_none_without_rates() -> None:
    usage = LLMTokenUsage(
        input_tokens=1_000,
        output_tokens=500,
        total_tokens=1_500,
    )

    assert calculate_cost_details(
        usage,
        input_cost_per_1k=0.0,
        output_cost_per_1k=0.0,
    ) is None
