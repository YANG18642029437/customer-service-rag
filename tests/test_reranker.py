import json
import logging

from langchain_core.documents import Document

from src.domain.retrieval import RetrievedChunk


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_dashscope_reranker_orders_documents_and_attaches_scores():
    from src.adapters.dashscope.reranker import DashScopeReranker

    captured = {}

    def fake_opener(request, *, timeout):
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        captured["authorization"] = request.headers["Authorization"]
        return FakeResponse(
            {
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.91},
                        {"index": 0, "relevance_score": 0.72},
                    ]
                }
            }
        )

    reranker = DashScopeReranker(
        api_key="test-key",
        model="qwen3-rerank",
        endpoint="https://example.com/reranks",
        instruction="Retrieve relevant passages.",
        timeout_seconds=3,
        opener=fake_opener,
    )
    documents = [
        Document(page_content="片段 A", metadata={"chunk_index": 0}),
        Document(page_content="片段 B", metadata={"chunk_index": 1}),
        Document(page_content="片段 C", metadata={"chunk_index": 2}),
    ]

    reranked = reranker.rerank(
        query="问题",
        documents=documents,
        top_n=2,
    )

    assert [document.page_content for document in reranked] == [
        "片段 C",
        "片段 A",
    ]
    assert reranked[0].metadata["rerank_score"] == 0.91
    assert reranked[0].metadata["rerank_model"] == "qwen3-rerank"
    assert captured["timeout"] == 3
    assert captured["authorization"] == "Bearer test-key"
    assert captured["payload"]["query"] == "问题"
    assert captured["payload"]["documents"] == ["片段 A", "片段 B", "片段 C"]
    assert captured["payload"]["top_n"] == 2
    assert captured["payload"]["instruct"] == "Retrieve relevant passages."
    assert "return_documents" not in captured["payload"]


def test_dashscope_reranker_fills_missing_results_with_original_order():
    from src.adapters.dashscope.reranker import DashScopeReranker

    reranker = DashScopeReranker(
        api_key="test-key",
        opener=lambda *_args, **_kwargs: FakeResponse(
            {"results": [{"index": 1, "score": 0.8}]}
        ),
    )
    documents = [
        Document(page_content="片段 A"),
        Document(page_content="片段 B"),
        Document(page_content="片段 C"),
    ]

    reranked = reranker.rerank(
        query="问题",
        documents=documents,
        top_n=3,
    )

    assert [document.page_content for document in reranked] == [
        "片段 B",
        "片段 A",
        "片段 C",
    ]


def test_reranking_retriever_reranks_base_candidates(caplog):
    from src.adapters.dashscope.reranker import RerankingRetriever

    class FakeBaseRetriever:
        def invoke(self, query):
            assert query == "问题"
            return [
                Document(page_content="候选 1"),
                Document(page_content="候选 2"),
            ]

    class FakeReranker:
        def rerank(self, *, query, documents, top_n):
            assert query == "问题"
            assert top_n == 2
            return [documents[1], documents[0]]

    clock_values = iter((2.0, 2.3, 2.8))
    retriever = RerankingRetriever(
        base_retriever=FakeBaseRetriever(),
        reranker=FakeReranker(),
        top_k=1,
        clock=lambda: next(clock_values),
    )

    with caplog.at_level(logging.INFO, logger="rag.performance"):
        assert retriever.invoke("问题")[0].page_content == "候选 2"

    assert "event=reranking_retrieval_finished" in caplog.text
    assert "candidate_retrieval_ms=300.0" in caplog.text
    assert "rerank_ms=500.0" in caplog.text
    assert "total_ms=800.0" in caplog.text


def test_dashscope_chunk_reranker_converts_domain_chunks() -> None:
    from src.adapters.dashscope.reranker import DashScopeChunkReranker

    class FakeDashScopeReranker:
        def rerank(self, *, query, documents, top_n):
            assert query == "售后怎么退货？"
            assert top_n == 1
            assert [document.page_content for document in documents] == [
                "退货入口在订单详情。",
                "破损需要提交照片。",
            ]
            metadata = dict(documents[1].metadata)
            metadata["rerank_score"] = 0.92
            return [
                Document(
                    page_content=documents[1].page_content,
                    metadata=metadata,
                )
            ]

    chunks = (
        RetrievedChunk(
            chunk_id="chunk-a",
            document_id="doc-a",
            content="退货入口在订单详情。",
            metadata={"file_name": "售后.md", "chunk_index": 0},
        ),
        RetrievedChunk(
            chunk_id="chunk-b",
            document_id="doc-b",
            content="破损需要提交照片。",
            metadata={"file_name": "破损.md", "chunk_index": 1},
        ),
    )

    reranker = DashScopeChunkReranker(reranker=FakeDashScopeReranker())

    reranked = reranker.rerank(
        query="售后怎么退货？",
        chunks=chunks,
        top_n=1,
    )

    assert len(reranked) == 1
    assert reranked[0].chunk_id == "chunk-b"
    assert reranked[0].document_id == "doc-b"
    assert reranked[0].score == 0.92
    assert reranked[0].metadata["rerank_score"] == 0.92
