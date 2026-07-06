import logging

from langchain_core.documents import Document


def test_tokenize_for_bm25_splits_chinese_chars_and_ascii_words():
    from src.adapters.legacy.hybrid_retriever import tokenize_for_bm25

    assert tokenize_for_bm25("时间 ROI 80/20") == (
        "时间roi",
        "80",
        "20",
        "时",
        "间",
        "roi",
    )


def test_tokenize_for_bm25_keeps_domain_terms():
    from src.adapters.legacy.hybrid_retriever import tokenize_for_bm25

    tokens = tokenize_for_bm25(
        "时间管理的核心是提升时间 ROI，重要不紧急事项要优先。"
    )

    assert "时间管理" in tokens
    assert "时间roi" in tokens
    assert "重要不紧急" in tokens
    assert "时" in tokens
    assert "间" in tokens


def test_bm25_retriever_ranks_keyword_matches():
    from src.adapters.legacy.hybrid_retriever import BM25Retriever

    retriever = BM25Retriever(
        documents=[
            Document(page_content="天气很好，适合散步。"),
            Document(page_content="时间管理的核心是提升时间 ROI。"),
            Document(page_content="复盘可以帮助学习。"),
        ],
        k=2,
    )

    results = retriever.invoke("时间管理 ROI")

    assert results[0].page_content == "时间管理的核心是提升时间 ROI。"
    assert results[0].metadata["bm25_score"] > 0


def test_hybrid_retriever_merges_vector_and_bm25_results_without_duplicates(
    caplog,
):
    from src.adapters.legacy.hybrid_retriever import BM25Retriever, HybridRetriever

    class FakeVectorRetriever:
        def invoke(self, query):
            assert query == "时间管理"
            return [
                Document(
                    page_content="时间管理的核心是提升时间 ROI。",
                    metadata={"source": "a.md", "chunk_index": 1},
                ),
                Document(
                    page_content="普通学习方法。",
                    metadata={"source": "b.md", "chunk_index": 2},
                ),
            ]

    bm25_retriever = BM25Retriever(
        documents=[
            Document(
                page_content="时间管理的核心是提升时间 ROI。",
                metadata={"source": "a.md", "chunk_index": 1},
            ),
            Document(
                page_content="时间管理需要复盘和计划。",
                metadata={"source": "c.md", "chunk_index": 3},
            ),
        ],
        k=2,
    )
    clock_values = iter((1.0, 1.2, 1.25, 1.26))
    hybrid = HybridRetriever(
        vector_retriever=FakeVectorRetriever(),
        bm25_retriever=bm25_retriever,
        k=3,
        clock=lambda: next(clock_values),
    )

    with caplog.at_level(logging.INFO, logger="rag.performance"):
        results = hybrid.invoke("时间管理")

    assert len(results) == 3
    assert results[0].page_content == "时间管理的核心是提升时间 ROI。"
    assert results[0].metadata["retrieval_sources"] == ("bm25", "vector")
    assert [document.metadata["source"] for document in results] == [
        "a.md",
        "b.md",
        "c.md",
    ]
    assert "event=hybrid_retrieval_finished" in caplog.text
    assert "vector_ms=200.0" in caplog.text
    assert "bm25_ms=50.0" in caplog.text
    assert "merge_ms=10.0" in caplog.text
