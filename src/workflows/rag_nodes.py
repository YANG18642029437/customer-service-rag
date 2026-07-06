from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

from src.domain.answer import WorkflowTraceStep
from src.domain.observability import GeneratedText, RewrittenQuestions
from src.domain.retrieval import RetrievedChunk
from src.interfaces.answer_generator import AnswerGenerator
from src.interfaces.question_rewriter import QuestionRewriter
from src.interfaces.reranker import Reranker
from src.interfaces.retriever import Retriever
from src.logging_config import log_performance
from src.workflows.rag_state import RAGState


RAGNodeUpdate = dict[str, Any]
QuestionRewriteNode = Callable[[RAGState], RAGNodeUpdate]
RetrieveNode = Callable[[RAGState], RAGNodeUpdate]
RerankNode = Callable[[RAGState], RAGNodeUpdate]
GenerateNode = Callable[[RAGState], RAGNodeUpdate]


class IdentityQuestionRewriter:
    """默认不额外改写，只让节点保留原问题。"""

    def rewrite(self, question: str) -> tuple[str, ...]:
        return ()


def create_rewrite_question_node(
    question_rewriter: QuestionRewriter,
    *,
    max_queries: int = 4,
) -> QuestionRewriteNode:
    """创建负责把用户问题改写为多路检索 query 的 LangGraph 节点。"""

    def rewrite_question(state: RAGState) -> RAGNodeUpdate:
        question = state["question"]
        started_at = perf_counter()
        rewrite_result = question_rewriter.rewrite(question)
        variants = (
            rewrite_result.queries
            if isinstance(rewrite_result, RewrittenQuestions)
            else rewrite_result
        )
        rewritten_questions = _normalize_queries(
            question,
            variants,
            max_queries=max_queries,
        )
        log_performance(
            "rag_question_rewrite_finished",
            question_chars=len(question),
            rewritten_questions=len(rewritten_questions),
            rewrite_ms=(perf_counter() - started_at) * 1000,
        )
        update: RAGNodeUpdate = {
            "rewritten_questions": rewritten_questions,
            "workflow_trace": (
                WorkflowTraceStep(
                    node_id="rewrite_question",
                    title="改写用户问题",
                    input={"question": question},
                    output={
                        "query_count": len(rewritten_questions),
                        "queries": list(rewritten_questions),
                    },
                ),
            ),
        }
        if isinstance(rewrite_result, RewrittenQuestions):
            update["generation_traces"] = (rewrite_result.generation,)
        return update

    return rewrite_question


def create_retrieve_node(retriever: Retriever) -> RetrieveNode:
    """创建负责按多个改写问题调用检索接口的 LangGraph 节点。"""

    def retrieve(state: RAGState) -> RAGNodeUpdate:
        question = state["question"]
        queries = state.get("rewritten_questions") or (question,)
        started_at = perf_counter()
        chunks_by_query: list[tuple[str, tuple[RetrievedChunk, ...]]] = []
        for query in queries:
            chunks_by_query.append((query, tuple(retriever.retrieve(query))))
        chunks = _dedupe_chunks(chunks_by_query)
        log_performance(
            "rag_retrieval_finished",
            question_chars=len(question),
            queries=len(queries),
            chunks=len(chunks),
            retrieval_ms=(perf_counter() - started_at) * 1000,
        )
        return {
            "chunks": chunks,
            "workflow_trace": (
                WorkflowTraceStep(
                    node_id="retrieve",
                    title="多问题检索",
                    input={"queries": list(queries)},
                    output={
                        "query_count": len(queries),
                        "chunk_count": len(chunks),
                        "queries": [
                            {
                                "query": query,
                                "chunk_count": len(query_chunks),
                            }
                            for query, query_chunks in chunks_by_query
                        ],
                        "chunks": _chunk_summaries(chunks),
                    },
                ),
            ),
        }

    return retrieve


def create_rerank_node(
    reranker: Reranker,
    *,
    final_top_k: int,
) -> RerankNode:
    """创建负责对多问题合并候选做全局重排的 LangGraph 节点。"""

    def rerank(state: RAGState) -> RAGNodeUpdate:
        question = state["question"]
        candidate_chunks = state.get("chunks", ())
        started_at = perf_counter()
        reranked_chunks = reranker.rerank(
            query=question,
            chunks=candidate_chunks,
            top_n=final_top_k,
        )
        log_performance(
            "rag_reranking_finished",
            question_chars=len(question),
            candidates=len(candidate_chunks),
            chunks=len(reranked_chunks),
            rerank_ms=(perf_counter() - started_at) * 1000,
        )
        return {
            "chunks": reranked_chunks,
            "workflow_trace": (
                WorkflowTraceStep(
                    node_id="rerank",
                    title="全局重排序",
                    input={
                        "question": question,
                        "candidate_count": len(candidate_chunks),
                        "chunks": _chunk_refs(candidate_chunks),
                    },
                    output={
                        "chunk_count": len(reranked_chunks),
                        "chunks": _chunk_summaries(reranked_chunks),
                    },
                ),
            ),
        }

    return rerank


def create_generate_node(generator: AnswerGenerator) -> GenerateNode:
    """创建只负责调用回答生成接口的 LangGraph 节点。"""

    def generate(state: RAGState) -> RAGNodeUpdate:
        question = state["question"]
        chunks = state.get("chunks", ())
        started_at = perf_counter()
        generation_result = generator.generate(
            question=question,
            chunks=chunks,
        )
        answer = (
            generation_result.text
            if isinstance(generation_result, GeneratedText)
            else str(generation_result)
        )
        log_performance(
            "rag_generation_finished",
            question_chars=len(question),
            context_chunks=len(chunks),
            answer_chars=len(answer),
            generation_ms=(perf_counter() - started_at) * 1000,
        )
        update: RAGNodeUpdate = {
            "answer": answer,
            "workflow_trace": (
                WorkflowTraceStep(
                    node_id="generate",
                    title="生成回答",
                    input={
                        "question": question,
                        "chunk_count": len(chunks),
                        "chunks": _chunk_refs(chunks),
                    },
                    output={
                        "answer": answer,
                        "answer_chars": len(answer),
                    },
                ),
            ),
        }
        if isinstance(generation_result, GeneratedText):
            update["generation_traces"] = (generation_result.generation,)
        return update

    return generate


def _normalize_queries(
    original_question: str,
    variants: tuple[str, ...],
    *,
    max_queries: int,
) -> tuple[str, ...]:
    limit = max(1, max_queries)
    queries: list[str] = []
    seen: set[str] = set()
    for candidate in (original_question, *variants):
        query = " ".join(candidate.split())
        if not query:
            continue
        key = query.casefold()
        if key in seen:
            continue
        seen.add(key)
        queries.append(query)
        if len(queries) >= limit:
            break
    return tuple(queries)


def _dedupe_chunks(
    chunks_by_query: list[tuple[str, tuple[RetrievedChunk, ...]]],
) -> tuple[RetrievedChunk, ...]:
    chunks: list[RetrievedChunk] = []
    seen: set[str] = set()
    for _query, query_chunks in chunks_by_query:
        for chunk in query_chunks:
            key = chunk.chunk_id
            if key in seen:
                continue
            seen.add(key)
            chunks.append(chunk)
    return tuple(chunks)


def _chunk_summaries(chunks: tuple[RetrievedChunk, ...]) -> list[dict[str, Any]]:
    return [
        {
            "rank": index,
            "chunk_id": chunk.chunk_id,
            "file_name": _chunk_file_name(chunk),
            "chunk_index": chunk.metadata.get("chunk_index", 0),
            "score": chunk.score,
            "preview": _preview(chunk.content, limit=120),
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def _chunk_refs(chunks: tuple[RetrievedChunk, ...]) -> list[dict[str, Any]]:
    return [
        {
            "rank": index,
            "chunk_id": chunk.chunk_id,
            "file_name": _chunk_file_name(chunk),
            "chunk_index": chunk.metadata.get("chunk_index", 0),
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def _chunk_file_name(chunk: RetrievedChunk) -> str:
    source = chunk.metadata.get("file_name") or chunk.metadata.get("source")
    return str(source) if source else "未知来源"


def _preview(content: str, *, limit: int) -> str:
    normalized = " ".join(content.split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit]}..."
