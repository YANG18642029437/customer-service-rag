import json

import pytest


def test_load_evaluation_dataset_parses_items(tmp_path):
    from src.evaluation.dataset_loader import load_evaluation_dataset

    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(
            {
                "dataset_name": "demo_v1",
                "source_document": "demo.md",
                "language": "zh-CN",
                "description": "demo",
                "evaluation_dimensions": ["事实准确性"],
                "items": [
                    {
                        "id": "q_001",
                        "question": "问题是什么？",
                        "reference_answer": "这是参考答案。",
                        "key_points": ["关键点一", "关键点二"],
                        "relevant_evidence": [
                            {
                                "source": "demo.md",
                                "quote": "这是用于回答问题的原文证据。",
                            }
                        ],
                        "difficulty": "easy",
                        "question_type": "事实检索",
                        "eval_focus": "测试",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    dataset = load_evaluation_dataset(path)

    assert dataset.dataset_name == "demo_v1"
    assert len(dataset.items) == 1
    assert dataset.items[0].key_points == ("关键点一", "关键点二")
    assert dataset.items[0].relevant_evidence[0].source == "demo.md"
    assert (
        dataset.items[0].relevant_evidence[0].quote
        == "这是用于回答问题的原文证据。"
    )


def test_load_evaluation_dataset_rejects_duplicate_ids(tmp_path):
    from src.evaluation.dataset_loader import load_evaluation_dataset

    item = {
        "id": "q_001",
        "question": "问题是什么？",
        "reference_answer": "答案。",
        "key_points": ["关键点"],
        "relevant_evidence": [
            {"source": "demo.md", "quote": "答案对应的原文证据。"}
        ],
        "difficulty": "easy",
        "question_type": "事实检索",
        "eval_focus": "测试",
    }
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(
            {
                "dataset_name": "demo_v1",
                "source_document": "demo.md",
                "language": "zh-CN",
                "description": "demo",
                "evaluation_dimensions": [],
                "items": [item, item],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="重复"):
        load_evaluation_dataset(path)


def test_repository_evaluation_dataset_contains_ten_items():
    from src.config import settings
    from src.evaluation.dataset_loader import load_evaluation_dataset

    dataset = load_evaluation_dataset(settings.evaluation_dataset_path)

    assert dataset.dataset_name == "customer_service_eval_v1"
    assert len(dataset.items) == 3
    assert all(item.key_points for item in dataset.items)
    assert all(item.relevant_evidence for item in dataset.items)


def test_load_evaluation_dataset_requires_relevant_evidence(tmp_path):
    from src.evaluation.dataset_loader import load_evaluation_dataset

    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps(
            {
                "dataset_name": "demo_v1",
                "source_document": "demo.md",
                "language": "zh-CN",
                "description": "demo",
                "evaluation_dimensions": [],
                "items": [
                    {
                        "id": "q_001",
                        "question": "问题是什么？",
                        "reference_answer": "答案。",
                        "key_points": ["关键点"],
                        "difficulty": "easy",
                        "question_type": "事实检索",
                        "eval_focus": "测试",
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="relevant_evidence"):
        load_evaluation_dataset(path)
