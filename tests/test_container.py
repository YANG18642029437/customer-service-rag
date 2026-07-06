from src.domain.retrieval import RetrievedChunk


class FakeRetriever:
    def retrieve(self, query: str) -> tuple[RetrievedChunk, ...]:
        return ()


class FakeGenerator:
    def generate(self, *, question, chunks):
        return "answer"


def test_container_builds_workflow_from_concrete_adapters(monkeypatch) -> None:
    from src import container

    embeddings = object()
    store = object()
    model = object()
    retriever = FakeRetriever()
    generator = FakeGenerator()
    question_rewriter = object()
    workflow = object()
    captured = {}

    monkeypatch.setattr(container, "create_embeddings", lambda: embeddings)
    monkeypatch.setattr(
        container,
        "load_vector_store",
        lambda value: store if value is embeddings else None,
    )
    monkeypatch.setattr(
        container,
        "create_legacy_retriever",
        lambda value, **options: (
            captured.update(store=value, options=options) or retriever
        ),
    )
    monkeypatch.setattr(container, "create_chat_model", lambda: model)
    monkeypatch.setattr(
        container,
        "DashScopeAnswerGenerator",
        lambda model: generator,
    )
    monkeypatch.setattr(
        container,
        "DashScopeQuestionRewriter",
        lambda model: question_rewriter,
    )
    monkeypatch.setattr(
        container,
        "build_rag_workflow",
        lambda **dependencies: (
            captured.update(dependencies=dependencies) or workflow
        ),
    )

    result = container.build_configured_workflow(
        with_hybrid=True,
        with_reranker=False,
    )

    assert result is workflow
    assert captured["store"] is store
    assert captured["options"] == {
        "with_hybrid": True,
        "with_reranker": False,
    }
    assert captured["dependencies"] == {
        "question_rewriter": question_rewriter,
        "retriever": retriever,
        "reranker": None,
        "generator": generator,
        "final_top_k": 4,
    }


def test_container_uses_workflow_level_reranker_for_legacy_backend(
    monkeypatch,
) -> None:
    from src import container

    embeddings = object()
    store = object()
    retriever = FakeRetriever()
    reranker = object()
    generator = FakeGenerator()
    question_rewriter = object()
    workflow = object()
    captured = {}

    monkeypatch.setattr(container, "create_embeddings", lambda: embeddings)
    monkeypatch.setattr(container, "load_vector_store", lambda _value: store)
    monkeypatch.setattr(
        container,
        "create_legacy_retriever",
        lambda value, **options: (
            captured.update(store=value, options=options) or retriever
        ),
    )
    monkeypatch.setattr(container, "create_chunk_reranker", lambda: reranker)
    monkeypatch.setattr(container, "create_chat_model", lambda: object())
    monkeypatch.setattr(
        container,
        "DashScopeAnswerGenerator",
        lambda model: generator,
    )
    monkeypatch.setattr(
        container,
        "DashScopeQuestionRewriter",
        lambda model: question_rewriter,
    )
    monkeypatch.setattr(
        container,
        "build_rag_workflow",
        lambda **dependencies: (
            captured.update(dependencies=dependencies) or workflow
        ),
    )

    result = container.build_configured_workflow(
        with_hybrid=True,
        with_reranker=True,
    )

    assert result is workflow
    assert captured["options"] == {
        "with_hybrid": True,
        "with_reranker": False,
        "candidate_k": container.settings.hybrid_candidate_k,
    }
    assert captured["dependencies"]["retriever"] is retriever
    assert captured["dependencies"]["reranker"] is reranker
    assert captured["dependencies"]["final_top_k"] == container.settings.retrieval_k


def test_container_selects_llamaindex_retriever_from_configuration(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from src import container

    retriever = FakeRetriever()
    generator = FakeGenerator()
    question_rewriter = object()
    workflow = object()
    captured = {}
    monkeypatch.setattr(
        container,
        "settings",
        SimpleNamespace(
            retrieval_backend="llamaindex",
            chroma_dir="data",
            llamaindex_collection_name="llamaindex-test",
            retrieval_k=4,
        ),
    )
    monkeypatch.setattr(
        container,
        "LlamaIndexRetriever",
        lambda **kwargs: captured.update(retriever_kwargs=kwargs) or retriever,
    )
    monkeypatch.setattr(container, "create_chat_model", lambda: object())
    monkeypatch.setattr(
        container,
        "DashScopeAnswerGenerator",
        lambda model: generator,
    )
    monkeypatch.setattr(
        container,
        "DashScopeQuestionRewriter",
        lambda model: question_rewriter,
    )
    monkeypatch.setattr(
        container,
        "build_rag_workflow",
        lambda **dependencies: (
            captured.update(dependencies=dependencies) or workflow
        ),
    )

    result = container.build_configured_workflow(
        with_hybrid=False,
        with_reranker=False,
    )

    assert result is workflow
    assert captured["retriever_kwargs"] == {
        "persist_directory": "data",
        "collection_name": "llamaindex-test",
        "top_k": 4,
    }
    assert captured["dependencies"]["retriever"] is retriever
    assert captured["dependencies"]["question_rewriter"] is question_rewriter


def test_container_injects_rag_tracer_into_question_service(monkeypatch) -> None:
    from src import container

    tracer = object()
    service = object()
    captured = {}

    monkeypatch.setattr(container, "create_rag_tracer", lambda value: tracer)
    monkeypatch.setattr(
        container,
        "QuestionAnsweringService",
        lambda **kwargs: captured.update(kwargs) or service,
    )

    result = container.create_question_answering_service()

    assert result is service
    assert captured == {
        "workflow_factory": container.build_configured_workflow,
        "rag_tracer": tracer,
    }


def test_container_wires_ragas_and_langfuse_into_evaluation_service(
    monkeypatch,
) -> None:
    from src import container

    question_service = object()
    evaluation_service = object()
    captured = {}

    monkeypatch.setattr(
        container,
        "EvaluationService",
        lambda **kwargs: captured.update(kwargs) or evaluation_service,
    )

    result = container.create_evaluation_service(question_service)

    assert result is evaluation_service
    assert captured["question_answering_service"] is question_service
    assert captured["embeddings_factory"] is container.create_embeddings
    assert captured["answer_evaluator_factory"] is container._create_answer_evaluator
    assert captured["judge_factory"] is container._create_judge
    assert captured["ragas_evaluator_factory"] is container._create_ragas_evaluator
    assert captured["langfuse_client_factory"] is container._create_langfuse_client
