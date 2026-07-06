from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.interfaces.answer_generator import AnswerGenerator
from src.interfaces.question_rewriter import QuestionRewriter
from src.interfaces.reranker import Reranker
from src.interfaces.retriever import Retriever
from src.workflows.rag_nodes import (
    IdentityQuestionRewriter,
    create_generate_node,
    create_rerank_node,
    create_retrieve_node,
    create_rewrite_question_node,
)
from src.workflows.rag_state import RAGState


def build_rag_workflow(
    *,
    question_rewriter: QuestionRewriter | None = None,
    retriever: Retriever,
    reranker: Reranker | None = None,
    generator: AnswerGenerator,
    final_top_k: int = 4,
) -> Any:
    """构建 rewrite_question -> retrieve -> [rerank] -> generate 工作流。"""

    builder = StateGraph(RAGState)

    builder.add_node(
        "rewrite_question",
        create_rewrite_question_node(
            question_rewriter or IdentityQuestionRewriter()
        ),
    )

    builder.add_node("retrieve", create_retrieve_node(retriever))

    if reranker is not None:
        builder.add_node(
            "rerank",
            create_rerank_node(reranker, final_top_k=final_top_k),
        )

    builder.add_node("generate", create_generate_node(generator))

    # 构建连线
    builder.add_edge(START, "rewrite_question")

    builder.add_edge("rewrite_question", "retrieve")
    if reranker is not None:
        builder.add_edge("retrieve", "rerank")
        builder.add_edge("rerank", "generate")
    else:
        builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile()
