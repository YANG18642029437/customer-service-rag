from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import require_dashscope_api_key, settings
from src.domain.observability import (
    GeneratedText,
    LLMGenerationTrace,
    calculate_cost_details,
    estimate_usage,
    usage_from_langchain_message,
)
from src.domain.retrieval import RetrievedChunk


SYSTEM_PROMPT = """你是一个知识库问答助手。
请只根据用户提供的检索上下文回答问题，不要把外部常识伪装成知识库内容。
如果上下文不足以回答，请明确说“知识库中没有足够信息回答这个问题”。
回答使用简洁、清晰的中文。"""


def create_chat_model() -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.chat_model,
        api_key=require_dashscope_api_key(),
        base_url=settings.dashscope_base_url,
        temperature=0,
        max_retries=3,
        streaming=True,
        extra_body={"enable_thinking": False},
        use_responses_api=False,
    )


class DashScopeAnswerGenerator:
    """使用百炼兼容聊天模型，根据领域片段生成受约束回答。"""

    def __init__(self, *, model: Any):
        self._model = model

    def generate(
        self,
        *,
        question: str,
        chunks: tuple[RetrievedChunk, ...],
    ) -> GeneratedText:
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"用户问题：{question}\n\n"
                    f"检索上下文：\n{_format_context(chunks)}"
                )
            ),
        ]
        response = self._model.invoke(messages)
        content = getattr(response, "content", response)
        answer = content if isinstance(content, str) else str(content)
        input_text = _messages_text(messages)
        usage = usage_from_langchain_message(response) or estimate_usage(
            input_text=input_text,
            output_text=answer,
        )
        return GeneratedText(
            text=answer,
            generation=LLMGenerationTrace(
                node_id="generate",
                name="generate_answer",
                input={
                    "question": question,
                    "chunks": _chunk_payloads(chunks),
                    "messages": _messages_payload(messages),
                },
                output=answer,
                model=_model_name(self._model) or settings.chat_model,
                usage=usage,
                cost_details=calculate_cost_details(
                    usage,
                    input_cost_per_1k=settings.langfuse_input_cost_per_1k,
                    output_cost_per_1k=settings.langfuse_output_cost_per_1k,
                ),
                metadata={"usage_source": usage.source},
            ),
        )


def _format_context(chunks: tuple[RetrievedChunk, ...]) -> str:
    if not chunks:
        return "未检索到相关知识库片段。"

    sections: list[str] = []
    for chunk in chunks:
        file_name = str(chunk.metadata.get("file_name", "未知来源"))
        chunk_index = chunk.metadata.get("chunk_index", 0)
        sections.append(
            f"[来源: {file_name} | 片段: {int(chunk_index) + 1}]\n"
            f"{chunk.content}"
        )
    return "\n\n".join(sections)


def _chunk_payloads(chunks: tuple[RetrievedChunk, ...]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": chunk.chunk_id,
            "document_id": chunk.document_id,
            "content": chunk.content,
            "metadata": dict(chunk.metadata),
            "score": chunk.score,
        }
        for chunk in chunks
    ]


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
