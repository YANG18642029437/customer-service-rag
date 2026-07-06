import csv
import json

from src.evaluation.reporters.csv_reporter import write_summary_report
from src.evaluation.reporters.json_reporter import write_detail_report


def test_reporters_write_detail_json_and_summary_csv(tmp_path):
    from tests.test_evaluation import _dataset, FakeQuestionAnsweringService
    from tests.test_evaluation import FakeAnswerEvaluator
    from src.evaluation.runner import run_evaluation

    run = run_evaluation(
        dataset=_dataset(),
        question_answering_service=FakeQuestionAnsweringService(),
        answer_evaluator=FakeAnswerEvaluator(),
        judge=None,
        configuration={"top_k": 2, "embedding_model": "demo"},
        with_hybrid=True,
        with_reranker=True,
    )

    detail_json = write_detail_report(
        run,
        output_dir=tmp_path,
        report_stem="demo-report",
    )
    summary_csv = write_summary_report(
        run,
        output_dir=tmp_path,
        report_stem="demo-report",
    )

    detail = json.loads(detail_json.read_text(encoding="utf-8"))
    with summary_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert detail["dataset_name"] == "demo_v1"
    assert detail["cases"][0]["scores"]["answer_similarity"] == 0.75
    assert rows[0]["case_count"] == "2"
    assert rows[0]["embedding_model"] == "demo"
