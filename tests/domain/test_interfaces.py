from src.domain.answer import RAGQueryResult
from src.domain.document import IndexBuildResult
from src.domain.evaluation import EvaluationItem, JudgeAssessment
from src.domain.retrieval import RetrievedChunk
from src.interfaces.answer_generator import AnswerGenerator
from src.interfaces.embedding_provider import EmbeddingProvider
from src.interfaces.evaluation_judge import EvaluationJudge
from src.interfaces.knowledge_indexer import KnowledgeIndexer
from src.interfaces.reranker import Reranker
from src.interfaces.retriever import Retriever


class FakeRetriever:
    def retrieve(self, query: str) -> tuple[RetrievedChunk, ...]:
        return ()


class FakeReranker:
    def rerank(
        self,
        *,
        query: str,
        chunks: tuple[RetrievedChunk, ...],
        top_n: int,
    ) -> tuple[RetrievedChunk, ...]:
        return chunks[:top_n]


class FakeAnswerGenerator:
    def generate(
        self,
        *,
        question: str,
        chunks: tuple[RetrievedChunk, ...],
    ) -> str:
        return question


class FakeKnowledgeIndexer:
    def rebuild(self) -> IndexBuildResult:
        return IndexBuildResult(document_count=0, chunk_count=0)


class FakeEmbeddingProvider:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text))] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text))]


class FakeEvaluationJudge:
    def evaluate(
        self,
        *,
        item: EvaluationItem,
        answer: str,
        documents: tuple[RetrievedChunk, ...],
    ) -> JudgeAssessment:
        return JudgeAssessment(
            context_relevance=(),
            key_point_coverage=(),
            correctness=1.0,
            faithfulness=1.0,
            answer_relevancy=1.0,
            overall_reason="通过",
            context_reasons=(),
            key_point_reasons=(),
        )


def test_interfaces_accept_structurally_compatible_implementations() -> None:
    assert isinstance(FakeRetriever(), Retriever)
    assert isinstance(FakeReranker(), Reranker)
    assert isinstance(FakeAnswerGenerator(), AnswerGenerator)
    assert isinstance(FakeKnowledgeIndexer(), KnowledgeIndexer)
    assert isinstance(FakeEmbeddingProvider(), EmbeddingProvider)
    assert isinstance(FakeEvaluationJudge(), EvaluationJudge)


def test_interface_modules_do_not_expose_api_result_types() -> None:
    assert RAGQueryResult.__module__ == "src.domain.answer"
