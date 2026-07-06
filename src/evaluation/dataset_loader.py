from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.domain.evaluation import (
    EvaluationDataset,
    EvaluationItem,
    EvidenceReference,
)


def _required_text(data: dict[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"评估数据字段 `{field}` 必须是非空字符串。")
    return value.strip()


def _string_tuple(data: dict[str, Any], field: str) -> tuple[str, ...]:
    value = data.get(field)
    if not isinstance(value, list):
        raise ValueError(f"评估数据字段 `{field}` 必须是字符串列表。")
    values = tuple(
        item.strip()
        for item in value
        if isinstance(item, str) and item.strip()
    )
    if field == "key_points" and not values:
        raise ValueError("每个评估问题至少需要一个关键点。")
    return values


def _evidence_tuple(
    data: dict[str, Any],
    field: str = "relevant_evidence",
) -> tuple[EvidenceReference, ...]:
    """校验 JSON 中的人工证据，并转换为不可变元组。"""

    value = data.get(field)
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"评估数据字段 `{field}` 必须是非空证据列表。"
        )

    evidence = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ValueError(
                f"评估数据字段 `{field}` 的每项必须是 JSON 对象。"
            )
        evidence.append(
            EvidenceReference(
                source=_required_text(entry, "source"),
                quote=_required_text(entry, "quote"),
            )
        )
    return tuple(evidence)


def load_evaluation_dataset(path: Path | str) -> EvaluationDataset:
    """读取并严格校验人工评估数据集。

    尽量在运行 RAG 前暴露缺字段、重复 ID 等标注错误，避免完成一轮模型调用
    后才发现评估数据不可用。
    """

    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"评估数据集不存在：{dataset_path}")

    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"评估数据集不是有效 JSON：{exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("评估数据集顶层必须是 JSON 对象。")

    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise ValueError("评估数据集至少需要一个问题。")

    items = []
    # 样本 ID 会进入明细报告，因此必须唯一，才能稳定定位失败案例。
    seen_ids: set[str] = set()
    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            raise ValueError("每个评估问题必须是 JSON 对象。")
        item_id = _required_text(raw_item, "id")
        if item_id in seen_ids:
            raise ValueError(f"评估问题 ID 重复：{item_id}")
        seen_ids.add(item_id)
        items.append(
            EvaluationItem(
                id=item_id,
                question=_required_text(raw_item, "question"),
                reference_answer=_required_text(
                    raw_item,
                    "reference_answer",
                ),
                key_points=_string_tuple(raw_item, "key_points"),
                relevant_evidence=_evidence_tuple(raw_item),
                difficulty=_required_text(raw_item, "difficulty"),
                question_type=_required_text(raw_item, "question_type"),
                eval_focus=_required_text(raw_item, "eval_focus"),
            )
        )

    return EvaluationDataset(
        dataset_name=_required_text(raw, "dataset_name"),
        source_document=_required_text(raw, "source_document"),
        language=_required_text(raw, "language"),
        description=_required_text(raw, "description"),
        evaluation_dimensions=_string_tuple(
            raw,
            "evaluation_dimensions",
        ),
        items=tuple(items),
    )
