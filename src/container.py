from __future__ import annotations

from time import perf_counter
from typing import Any

from src.adapters.chroma.collection import load_vector_store
from src.adapters.dashscope.answer_generator import (
    DashScopeAnswerGenerator,
    create_chat_model,
)
from src.adapters.dashscope.embedding import create_embeddings
from src.adapters.dashscope.evaluation_judge import QwenEvaluationJudge
from src.adapters.dashscope.question_rewriter import DashScopeQuestionRewriter
from src.adapters.dashscope.reranker import create_chunk_reranker
from src.adapters.legacy.retriever_factory import create_legacy_retriever
from src.adapters.legacy.knowledge_indexer import LegacyKnowledgeIndexer
from src.adapters.llamaindex.knowledge_indexer import (
    LlamaIndexKnowledgeIndexer,
)
from src.adapters.llamaindex.retriever import LlamaIndexRetriever
from src.config import settings
from src.evaluation.ragas_evaluator import RagasEvaluator
from src.evaluation.metrics.answer import EmbeddingAnswerEvaluator
from src.observability.langfuse_client import (
    create_langfuse_client,
    create_rag_tracer,
)
from src.services.knowledge_base_service import KnowledgeBaseService
from src.services.evaluation_service import EvaluationService
from src.services.question_answering_service import QuestionAnsweringService
from src.logging_config import log_performance
from src.workflows.rag_workflow import build_rag_workflow


def build_configured_workflow(
    *,
    with_hybrid: bool,
    with_reranker: bool,
) -> Any:
    """使用当前配置组装一次可缓存的 RAG 工作流。"""

    started_at = perf_counter()
    if settings.retrieval_backend == "llamaindex":
        embeddings_ready_at = started_at
        store_ready_at = started_at
        retriever = LlamaIndexRetriever(
            persist_directory=settings.chroma_dir,
            collection_name=settings.llamaindex_collection_name,
            top_k=(
                settings.rerank_candidate_k
                if with_reranker
                else settings.retrieval_k
            ),
        )
    elif settings.retrieval_backend == "legacy":
        embeddings = create_embeddings()
        embeddings_ready_at = perf_counter()
        store = load_vector_store(embeddings)
        store_ready_at = perf_counter()
        candidate_k = (
            settings.hybrid_candidate_k
            if with_hybrid and with_reranker
            else settings.rerank_candidate_k
            if with_reranker
            else None
        )
        retriever_options: dict[str, Any] = {
            "with_hybrid": with_hybrid,
            "with_reranker": False,
        }
        if candidate_k is not None:
            retriever_options["candidate_k"] = candidate_k
        retriever = create_legacy_retriever(store, **retriever_options)
    else:
        raise ValueError(
            "RAG_RETRIEVAL_BACKEND 只支持 legacy 或 llamaindex，"
            f"当前值：{settings.retrieval_backend}"
        )
    retriever_ready_at = perf_counter()
    chat_model = create_chat_model()
    generator = DashScopeAnswerGenerator(model=chat_model)
    question_rewriter = DashScopeQuestionRewriter(model=chat_model)
    reranker = create_chunk_reranker() if with_reranker else None

    # 构建workflow
    workflow = build_rag_workflow(
        question_rewriter=question_rewriter,
        retriever=retriever,
        reranker=reranker,
        generator=generator,
        final_top_k=settings.retrieval_k,
    )
    finished_at = perf_counter()
    log_performance(
        "graph_built",
        embeddings_setup_ms=(embeddings_ready_at - started_at) * 1000,
        vector_store_load_ms=(store_ready_at - embeddings_ready_at) * 1000,
        retriever_build_ms=(retriever_ready_at - store_ready_at) * 1000,
        graph_compile_ms=(finished_at - retriever_ready_at) * 1000,
        total_ms=(finished_at - started_at) * 1000,
        hybrid=with_hybrid,
        reranker=with_reranker,
    )
    return workflow


def create_question_answering_service() -> QuestionAnsweringService:
    """创建 FastAPI 使用的问答服务。"""

    return QuestionAnsweringService(
        workflow_factory=build_configured_workflow,
        rag_tracer=create_rag_tracer(settings),
    )


def create_knowledge_base_service() -> KnowledgeBaseService:
    """创建知识库构建服务。"""

    if settings.retrieval_backend == "llamaindex":
        indexer = LlamaIndexKnowledgeIndexer(
            source_dir=settings.source_dir,
            persist_directory=settings.chroma_dir,
            collection_name=settings.llamaindex_collection_name,
            docstore_path=settings.llamaindex_docstore_path,
        )
    elif settings.retrieval_backend == "legacy":
        indexer = LegacyKnowledgeIndexer()
    else:
        raise ValueError(
            "RAG_RETRIEVAL_BACKEND 只支持 legacy 或 llamaindex，"
            f"当前值：{settings.retrieval_backend}"
        )
    return KnowledgeBaseService(indexer=indexer)


def _create_answer_evaluator(embeddings: Any) -> EmbeddingAnswerEvaluator:
    return EmbeddingAnswerEvaluator(
        embeddings,
        key_point_similarity_threshold=(
            settings.key_point_similarity_threshold
        ),
        key_point_text_coverage_threshold=(
            settings.key_point_text_coverage_threshold
        ),
    )


def _create_judge() -> QwenEvaluationJudge:
    return QwenEvaluationJudge(create_chat_model())


def _create_ragas_evaluator() -> RagasEvaluator:
    return RagasEvaluator(
        metrics=settings.ragas_metrics,
        llm=create_chat_model(),
        embeddings=create_embeddings(),
    )


def _create_langfuse_client() -> Any | None:
    return create_langfuse_client(settings)


def create_evaluation_service(
    question_answering_service: QuestionAnsweringService,
) -> EvaluationService:
    """创建与线上问答共享同一服务实例的评估服务。"""

    return EvaluationService(
        question_answering_service=question_answering_service,
        embeddings_factory=create_embeddings,
        answer_evaluator_factory=_create_answer_evaluator,
        judge_factory=_create_judge,
        ragas_evaluator_factory=_create_ragas_evaluator,
        langfuse_client_factory=_create_langfuse_client,
    )
