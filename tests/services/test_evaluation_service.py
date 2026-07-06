from types import SimpleNamespace

from src.services.evaluation_service import EvaluationService


def test_evaluation_service_uses_the_production_question_service() -> None:
    question_service = object()
    dataset = object()
    embeddings = object()
    answer_evaluator = object()
    judge = object()
    ragas_evaluator = object()
    langfuse_client = object()
    run = object()
    reports = object()
    captured = {}

    def evaluation_runner(**kwargs):
        captured.update(kwargs)
        return run

    service = EvaluationService(
        question_answering_service=question_service,
        dataset_loader=lambda path: (
            captured.update(dataset_path=path) or dataset
        ),
        embeddings_factory=lambda: embeddings,
        answer_evaluator_factory=lambda value: (
            answer_evaluator if value is embeddings else None
        ),
        judge_factory=lambda: judge,
        ragas_evaluator_factory=lambda: ragas_evaluator,
        langfuse_client_factory=lambda: langfuse_client,
        langfuse_score_publisher=lambda value, *, client: captured.update(
            published_run=value,
            published_client=client,
        )
        or 3,
        evaluation_runner=evaluation_runner,
        report_writer=lambda value, *, output_dir: (
            captured.update(report_run=value, output_dir=output_dir)
            or reports
        ),
    )

    artifacts = service.evaluate(
        dataset_path="dataset.json",
        output_dir="reports",
        with_judge=True,
        with_ragas=True,
        publish_to_langfuse=True,
        with_hybrid=False,
        with_reranker=True,
    )

    assert captured["dataset_path"] == "dataset.json"
    assert captured["question_answering_service"] is question_service
    assert captured["dataset"] is dataset
    assert captured["answer_evaluator"] is answer_evaluator
    assert captured["judge"] is judge
    assert captured["ragas_evaluator"] is ragas_evaluator
    assert captured["with_hybrid"] is False
    assert captured["with_reranker"] is True
    assert captured["configuration"]["retrieval_backend"] == "legacy"
    assert captured["configuration"]["ragas_enabled"] is True
    assert captured["report_run"] is run
    assert captured["output_dir"] == "reports"
    assert captured["published_run"] is run
    assert captured["published_client"] is langfuse_client
    assert artifacts.run is run
    assert artifacts.reports is reports
