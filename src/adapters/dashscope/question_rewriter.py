from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import settings
from src.domain.observability import (
    LLMGenerationTrace,
    RewrittenQuestions,
    calculate_cost_details,
    estimate_usage,
    usage_from_langchain_message,
)


SYSTEM_PROMPT = """你是客服知识库 RAG 的改写用户问题节点。
请把用户问题改写为更适合向量检索和关键词检索的多个等价问题。
要求：
1. 保持原意，不回答问题，不新增用户没有表达的条件。
2. 覆盖口语表达、同义表达、关键实体补全和客服知识库常见问法。
3. 只输出 JSON 数组，数组元素是字符串，不要输出 Markdown 或解释。"""


class DashScopeQuestionRewriter:
    """使用聊天模型生成多个检索友好的问题改写。"""

    def __init__(self, *, model: Any, variant_count: int = 3):
        self._model = model
        self._variant_count = variant_count

    def rewrite(self, question: str) -> RewrittenQuestions:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"原始问题：{question}\n\n"
                    f"请输出 {self._variant_count} 个改写问题。"
                )
            ),
        ]
        response = self._model.invoke(messages)
        content = getattr(response, "content", response)
        content_text = content if isinstance(content, str) else str(content)
        variants = parse_rewritten_questions(content_text)[
            : self._variant_count
        ]
        input_text = _messages_text(messages)
        usage = usage_from_langchain_message(response) or estimate_usage(
            input_text=input_text,
            output_text=content_text,
        )
        return RewrittenQuestions(
            queries=variants,
            generation=LLMGenerationTrace(
                node_id="rewrite_question",
                name="rewrite_question",
                input={
                    "question": question,
                    "variant_count": self._variant_count,
                    "messages": _messages_payload(messages),
                },
                output=list(variants),
                model=_model_name(self._model),
                usage=usage,
                cost_details=calculate_cost_details(
                    usage,
                    input_cost_per_1k=settings.langfuse_input_cost_per_1k,
                    output_cost_per_1k=settings.langfuse_output_cost_per_1k,
                ),
                metadata={"usage_source": usage.source},
            ),
        )


def parse_rewritten_questions(content: str) -> tuple[str, ...]:
    """解析模型返回的问题列表，兼容 JSON 数组和普通编号列表。"""

    text = content.strip()
    if not text:
        return ()

    parsed = _parse_json_array(_extract_json_array(text))
    if parsed:
        return parsed
    return _parse_lines(text)


def _extract_json_array(text: str) -> str:
    fenced_match = re.search(
        r"```(?:json)?\s*(\[.*?\])\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced_match:
        return fenced_match.group(1)

    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _parse_json_array(text: str) -> tuple[str, ...]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return ()
    if not isinstance(value, list):
        return ()
    return _clean_questions(str(item) for item in value if isinstance(item, str))


def _parse_lines(text: str) -> tuple[str, ...]:
    lines = (
        re.sub(r"^\s*(?:[-*•]|\d+[.、)]?)\s*", "", line).strip()
        for line in text.splitlines()
    )
    return _clean_questions(lines)


def _clean_questions(candidates: Any) -> tuple[str, ...]:
    questions: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        question = " ".join(str(candidate).split())
        if not question:
            continue
        key = question.casefold()
        if key in seen:
            continue
        seen.add(key)
        questions.append(question)
    return tuple(questions)


def _messages_payload(messages: list[Any]) -> list[dict[str, str]]:
    return [
        {
            "role": message.__class__.__name__.removesuffix("Message").lower(),
            "content": str(getattr(message, "content", "")),
        }
        for message in messages
    ]


def _messages_text(messages: list[Any]) -> str:
    return "\n\n".join(
        str(getattr(message, "content", "")) for message in messages
    )


def _model_name(model: Any) -> str | None:
    value = getattr(model, "model_name", None) or getattr(model, "model", None)
    return str(value) if value else None
