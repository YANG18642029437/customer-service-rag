from __future__ import annotations

from tests.test_documents import _write_minimal_xlsx


def test_generate_evaluation_dataset_from_excel_creates_valid_dataset(
    tmp_path,
):
    from src.evaluation.dataset_loader import load_evaluation_dataset
    from src.evaluation.excel_dataset_generator import (
        generate_evaluation_dataset_from_excel,
        write_evaluation_dataset_from_excel,
    )

    source_path = tmp_path / "sample_customer_service_knowledge.xlsx"
    _write_minimal_xlsx(
        source_path,
        [
            ["问题", "答案"],
            [
                "补发申请的操作路径是什么？",
                "登录示例客服后台 - 售后管理 - 补发申请 - 填写订单号 - 上传凭证 - 确认提交。",
            ],
            [
                "补发申请有时间限制吗？",
                "签收后发现商品破损，需要在 48 小时内发起补发申请。",
            ],
        ],
        use_shared_strings=True,
        with_invalid_styles=True,
    )

    dataset = generate_evaluation_dataset_from_excel(
        source_path,
        dataset_name="excel_eval_demo",
        max_items=2,
    )

    assert dataset["dataset_name"] == "excel_eval_demo"
    assert dataset["source_document"] == "sample_customer_service_knowledge.xlsx"
    assert len(dataset["items"]) == 2
    assert dataset["items"][0]["id"] == "excel_001"
    assert dataset["items"][0]["question"] == "补发申请的操作路径是什么？"
    assert dataset["items"][0]["reference_answer"].startswith(
        "登录示例客服后台"
    )
    assert dataset["items"][0]["key_points"]
    assert dataset["items"][0]["relevant_evidence"] == [
        {
            "source": "sample_customer_service_knowledge.xlsx",
            "quote": (
                "登录示例客服后台 - 售后管理 - 补发申请 - 填写订单号 - "
                "上传凭证 - 确认提交。"
            ),
        }
    ]

    output_path = tmp_path / "generated_eval.json"
    write_evaluation_dataset_from_excel(
        source_path,
        output_path,
        dataset_name="excel_eval_demo",
        max_items=2,
    )
    loaded = load_evaluation_dataset(output_path)

    assert loaded.dataset_name == "excel_eval_demo"
    assert len(loaded.items) == 2
    assert (
        loaded.items[1].relevant_evidence[0].source
        == "sample_customer_service_knowledge.xlsx"
    )


def test_generate_evaluation_dataset_prefers_customer_facing_answers(
    tmp_path,
):
    from src.evaluation.excel_dataset_generator import (
        generate_evaluation_dataset_from_excel,
    )

    source_path = tmp_path / "sample_customer_service_knowledge.xlsx"
    _write_minimal_xlsx(
        source_path,
        [
            ["问题", "答案", "处理方案", "客服回复内容"],
            [
                "物流状态长时间不更新怎么办？",
                "",
                "等待系统同步。",
                "请先核对承运商轨迹，并在 24 小时后仍无更新时发起物流异常工单。",
            ],
        ],
        use_shared_strings=True,
        with_invalid_styles=True,
    )

    dataset = generate_evaluation_dataset_from_excel(
        source_path,
        dataset_name="excel_eval_demo",
        max_items=1,
    )

    assert dataset["items"][0]["reference_answer"] == (
        "请先核对承运商轨迹，并在 24 小时后仍无更新时发起物流异常工单。"
    )
