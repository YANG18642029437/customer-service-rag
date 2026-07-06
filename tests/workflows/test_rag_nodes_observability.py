from __future__ import annotations

from src.domain.observability import (
    GeneratedText,
    LLMGenerationTrace,
    LLMTokenUsage,
    RewrittenQuestions,
)
from src.domain.retrieval import RetrievedChunk
from src.workflows.rag_nodes import (
    create_generate_node,
    create_rewrite_question_node,
)


def test_rewrite_node_preserves_generation_trace_from_rewriter() -> None:
    generation = LLMGenerationTrace(
        node_id="rewrite_question",
        name="rewrite_question",
        input={"question": "怎么退货？"},
        output=["退货流程是什么？"],
        model="qwen-plus",
        usage=LLMTokenUsage(
            input_tokens=10,
            output_tokens=3,
            total_tokens=13,
            source="provider",
        ),
    )

    class Rewriter:
        def rewrite(self, question: str) -> RewrittenQuestions:
            assert question == "怎么退货？"
            return RewrittenQuestions(
                queries=("退货流程是什么？",),
                generation=generation,
            )

    update = create_rewrite_question_node(Rewriter())(
        {"question": "怎么退货？"}
    )

    assert update["rewritten_questions"] == (
        "怎么退货？",
        "退货流程是什么？",
    )
    assert update["generation_traces"] == (generation,)


def test_generate_node_preserves_generation_trace_from_generator() -> None:
    chunk = RetrievedChunk(
        chunk_id="chunk-1",
        document_id="doc-1",
        content="退货需要在签收后 7 天内申请。",
        metadata={},
    )
    generation = LLMGenerationTrace(
        node_id="generate",
        name="generate_answer",
        input={"question": "怎么退货？"},
        output="签收后 7 天内申请。",
        model="qwen-plus",
        usage=LLMTokenUsage(
            input_tokens=30,
            output_tokens=8,
            total_tokens=38,
            source="provider",
        ),
    )

    class Generator:
        def generate(
            self,
            *,
            question: str,
            chunks: tuple[RetrievedChunk, ...],
        ) -> GeneratedText:
            assert question == "怎么退货？"
            assert chunks == (chunk,)
            return GeneratedText(
                text="签收后 7 天内申请。",
                generation=generation,
            )

    update = create_generate_node(Generator())(
        {"question": "怎么退货？", "chunks": (chunk,)}
    )

    assert update["answer"] == "签收后 7 天内申请。"
    assert update["generation_traces"] == (generation,)
