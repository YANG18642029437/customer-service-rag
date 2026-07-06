from src.adapters.chroma.client import create_chroma_client


def test_create_chroma_client_uses_requested_persist_directory(tmp_path):
    client = create_chroma_client(tmp_path)
    collection = client.get_or_create_collection("demo")

    collection.add(ids=["1"], documents=["hello"], embeddings=[[1.0]])

    assert (tmp_path / "chroma.sqlite3").exists()
    assert client.get_collection("demo").count() == 1
