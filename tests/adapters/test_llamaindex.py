from __future__ import annotations

from tests.test_documents import _write_minimal_xlsx

from langchain_core.embeddings import Embeddings

from src.adapters.llamaindex.document_reader import load_documents
from src.adapters.llamaindex.knowledge_indexer import LlamaIndexKnowledgeIndexer
from src.adapters.llamaindex.retriever import LlamaIndexRetriever


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self._embed(text) for text in texts]

    def embed_query(self, text):
        return self._embed(text)

    @staticmethod
    def _embed(text):
        return [
            float("时间" in text),
            float("知识" in text),
            float(len(text) % 7) / 7,
        ]


def test_llamaindex_reader_generates_stable_document_ids_and_hashes(tmp_path):
    (tmp_path / "时间管理.md").write_text(
        "时间管理关注高价值工作的投入。",
        encoding="utf-8",
    )

    first = load_documents(tmp_path)
    second = load_documents(tmp_path)

    assert first[0].id_ == second[0].id_
    assert first[0].metadata["document_id"] == first[0].id_
    assert first[0].metadata["source_hash"] == second[0].metadata["source_hash"]
    assert first[0].metadata["file_name"] == "时间管理.md"


def test_llamaindex_reader_supports_xlsx(tmp_path):
    _write_minimal_xlsx(
        tmp_path / "售后知识库.xlsx",
        [
            ["问题", "答案"],
            ["商品破损怎么办", "签收后 48 小时内联系客服并提供照片。"],
        ],
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata["file_type"] == "xlsx"
    assert documents[0].metadata["file_name"] == "售后知识库.xlsx"
    assert "问题 | 答案" in documents[0].text
    assert "商品破损怎么办 | 签收后 48 小时内联系客服并提供照片。" in (
        documents[0].text
    )


def test_llamaindex_ingestion_and_retrieval_use_persistent_chroma(tmp_path):
    source_dir = tmp_path / "source"
    data_dir = tmp_path / "data"
    source_dir.mkdir()
    (source_dir / "时间管理.md").write_text(
        "时间管理应该优先安排高价值工作。" * 30,
        encoding="utf-8",
    )
    (source_dir / "知识管理.md").write_text(
        "知识管理包括输入、处理和输出。" * 30,
        encoding="utf-8",
    )
    embeddings_factory = FakeEmbeddings
    indexer = LlamaIndexKnowledgeIndexer(
        source_dir=source_dir,
        persist_directory=data_dir,
        collection_name="llamaindex-test",
        docstore_path=data_dir / "llamaindex-docstore.json",
        embeddings_factory=embeddings_factory,
        chunk_size=200,
        chunk_overlap=20,
    )

    first_result = indexer.rebuild()
    second_result = indexer.rebuild()
    retriever = LlamaIndexRetriever(
        persist_directory=data_dir,
        collection_name="llamaindex-test",
        embeddings_factory=embeddings_factory,
        top_k=2,
    )
    chunks = retriever.retrieve("如何安排时间？")

    assert first_result.document_count == 2
    assert first_result.chunk_count > 2
    assert second_result.chunk_count == 0
    assert chunks
    assert chunks[0].document_id
    assert chunks[0].chunk_id
    assert "时间管理" in chunks[0].content
    assert chunks[0].metadata["file_name"] == "时间管理.md"
