from langchain_core.documents import Document

from src.adapters.legacy.retriever_factory import create_legacy_retriever


class FakeVectorRetriever:
    def invoke(self, query: str) -> list[Document]:
        return [
            Document(
                page_content=f"命中：{query}",
                metadata={
                    "chroma_id": "chunk-1",
                    "source": "知识管理.md",
                    "chunk_index": 0,
                },
            )
        ]


class FakeStore:
    def __init__(self) -> None:
        self.search_kwargs = None

    def as_retriever(self, *, search_type, search_kwargs):
        assert search_type == "similarity"
        self.search_kwargs = search_kwargs
        return FakeVectorRetriever()


def test_retriever_factory_returns_domain_retriever_for_vector_search() -> None:
    store = FakeStore()

    retriever = create_legacy_retriever(
        store,
        with_hybrid=False,
        with_reranker=False,
    )
    chunks = retriever.retrieve("知识管理")

    assert store.search_kwargs == {"k": 4}
    assert chunks[0].chunk_id == "chunk-1"
    assert chunks[0].content == "命中：知识管理"


def test_retriever_factory_accepts_candidate_k_without_internal_reranker() -> None:
    store = FakeStore()

    retriever = create_legacy_retriever(
        store,
        with_hybrid=False,
        with_reranker=False,
        candidate_k=12,
    )

    retriever.retrieve("知识管理")

    assert store.search_kwargs == {"k": 12}
