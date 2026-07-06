from langchain_core.documents import Document

from src.adapters.legacy.retriever import LegacyRetrieverAdapter


class FakeLangChainRetriever:
    def __init__(self) -> None:
        self.queries: list[str] = []

    def invoke(self, query: str) -> list[Document]:
        self.queries.append(query)
        return [
            Document(
                page_content="时间管理首先需要识别高价值工作。",
                metadata={
                    "chroma_id": "chunk-7",
                    "source": "/knowledge/时间管理.docx",
                    "chunk_index": 7,
                    "rerank_score": 0.93,
                },
            )
        ]


def test_legacy_retriever_converts_langchain_documents_to_domain_chunks() -> None:
    base_retriever = FakeLangChainRetriever()
    retriever = LegacyRetrieverAdapter(base_retriever=base_retriever)

    chunks = retriever.retrieve("什么是高价值工作？")

    assert base_retriever.queries == ["什么是高价值工作？"]
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "chunk-7"
    assert chunks[0].document_id == "/knowledge/时间管理.docx"
    assert chunks[0].content == "时间管理首先需要识别高价值工作。"
    assert chunks[0].score == 0.93
    assert chunks[0].metadata["chunk_index"] == 7


def test_legacy_retriever_builds_stable_ids_when_chroma_id_is_missing() -> None:
    class RetrieverWithoutChromaId:
        def invoke(self, query: str) -> list[Document]:
            return [
                Document(
                    page_content="复盘需要记录事实。",
                    metadata={"source": "复盘.docx", "chunk_index": 2},
                )
            ]

    retriever = LegacyRetrieverAdapter(
        base_retriever=RetrieverWithoutChromaId()
    )

    first = retriever.retrieve("复盘")
    second = retriever.retrieve("复盘")

    assert first[0].chunk_id == second[0].chunk_id
    assert first[0].document_id == "复盘.docx"
