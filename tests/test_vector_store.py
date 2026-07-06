from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings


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


def test_rebuild_and_load_vector_store(tmp_path):
    from src.adapters.chroma.collection import (
        load_vector_store,
        rebuild_vector_store,
    )

    documents = [
        Document(
            page_content="时间管理强调持续提高时间投入产出。",
            metadata={"file_name": "时间管理.docx", "chunk_index": 0},
        ),
        Document(
            page_content="知识管理包含输入、处理和输出。",
            metadata={"file_name": "知识管理.md", "chunk_index": 0},
        ),
    ]

    rebuilt = rebuild_vector_store(
        documents,
        FakeEmbeddings(),
        persist_directory=tmp_path / "chroma",
        collection_name="test-rag",
    )
    loaded = load_vector_store(
        FakeEmbeddings(),
        persist_directory=tmp_path / "chroma",
        collection_name="test-rag",
    )

    assert rebuilt.get()["ids"]
    results = loaded.similarity_search("如何管理时间？", k=1)
    assert results[0].metadata["file_name"] == "时间管理.docx"


def test_rebuild_vector_store_keeps_other_data_in_persist_directory(tmp_path):
    from src.adapters.chroma.collection import rebuild_vector_store

    persist_directory = tmp_path / "data"
    persist_directory.mkdir()
    sentinel = persist_directory / "unrelated.txt"
    sentinel.write_text("keep me", encoding="utf-8")

    rebuild_vector_store(
        [
            Document(
                page_content="时间管理强调持续提高时间投入产出。",
                metadata={"file_name": "时间管理.docx", "chunk_index": 0},
            )
        ],
        FakeEmbeddings(),
        persist_directory=persist_directory,
        collection_name="test-rag",
    )

    assert sentinel.read_text(encoding="utf-8") == "keep me"


def test_load_vector_store_rejects_missing_index(tmp_path):
    from src.adapters.chroma.collection import load_vector_store

    try:
        load_vector_store(
            FakeEmbeddings(),
            persist_directory=tmp_path / "missing",
            collection_name="test-rag",
        )
    except FileNotFoundError as exc:
        assert "index" in str(exc).lower() or "索引" in str(exc)
    else:
        raise AssertionError("missing index should raise FileNotFoundError")
