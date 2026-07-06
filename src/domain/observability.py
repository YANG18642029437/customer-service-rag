from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class LLMTokenUsage:
    """Token usage normalized to Langfuse generation usage fields."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    source: str = "provider"

    def to_langfuse_usage_details(self) -> dict[str, int]:
        return {
            "input": self.input_tokens,
            "output": self.output_tokens,
            "total": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class LLMGenerationTrace:
    """A single LLM call that should become a Langfuse generation."""

    node_id: str
    name: str
    input: Any
    output: Any
    model: str | None = None
    usage: LLMTokenUsage | None = None
    cost_details: Mapping[str, float] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GeneratedText:
    text: str
    generation: LLMGenerationTrace


@dataclass(frozen=True, slots=True)
class RewrittenQuestions:
    queries: tuple[str, ...]
    generation: LLMGenerationTrace


def usage_from_langchain_message(message: Any) -> LLMTokenUsage | None:
    usage_metadata = getattr(message, "usage_metadata", None)
    usage = _usage_from_usage_metadata(usage_metadata)
    if usage is not None:
        return usage

    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, Mapping):
        return _usage_from_token_usage(response_metadata.get("token_usage"))
    return None


def estimate_usage(*, input_text: str, output_text: str) -> LLMTokenUsage:
    input_tokens = estimate_token_count(input_text)
    output_tokens = estimate_token_count(output_text)
    return LLMTokenUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        source="estimated",
    )


def calculate_cost_details(
    usage: LLMTokenUsage | None,
    *,
    input_cost_per_1k: float,
    output_cost_per_1k: float,
) -> dict[str, float] | None:
    if usage is None:
        return None
    if input_cost_per_1k <= 0 and output_cost_per_1k <= 0:
        return None

    input_cost = usage.input_tokens / 1000 * max(0.0, input_cost_per_1k)
    output_cost = usage.output_tokens / 1000 * max(0.0, output_cost_per_1k)
    return {
        "input": round(input_cost, 12),
        "output": round(output_cost, 12),
        "total": round(input_cost + output_cost, 12),
    }


def estimate_token_count(text: str) -> int:
    normalized = str(text or "")
    if not normalized:
        return 0
    return max(1, ceil(len(normalized) / 4))


def _usage_from_usage_metadata(value: Any) -> LLMTokenUsage | None:
    if not isinstance(value, Mapping):
        return None
    input_tokens = _int_or_none(value.get("input_tokens"))
    output_tokens = _int_or_none(value.get("output_tokens"))
    total_tokens = _int_or_none(value.get("total_tokens"))
    return _usage_or_none(input_tokens, output_tokens, total_tokens)


def _usage_from_token_usage(value: Any) -> LLMTokenUsage | None:
    if not isinstance(value, Mapping):
        return None
    input_tokens = _int_or_none(
        value.get("prompt_tokens", value.get("input_tokens"))
    )
    output_tokens = _int_or_none(
        value.get("completion_tokens", value.get("output_tokens"))
    )
    total_tokens = _int_or_none(value.get("total_tokens"))
    return _usage_or_none(input_tokens, output_tokens, total_tokens)


def _usage_or_none(
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
) -> LLMTokenUsage | None:
    if input_tokens is None and output_tokens is None and total_tokens is None:
        return None
    input_value = input_tokens or 0
    output_value = output_tokens or 0
    total_value = total_tokens
    if total_value is None:
        total_value = input_value + output_value
    return LLMTokenUsage(
        input_tokens=input_value,
        output_tokens=output_value,
        total_tokens=total_value,
        source="provider",
    )


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
