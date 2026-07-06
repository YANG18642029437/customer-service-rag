from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.adapters.excel_reader import SpreadsheetSheet, read_xlsx_sheets


QUESTION_HEADERS = ("问题", "客户问题", "用户问题", "咨询问题")
ANSWER_HEADERS = (
    "答案",
    "回复",
    "回答",
    "客服回复内容",
    "机器人回复内容",
    "处理方案",
    "解决方案",
)
SEGMENT_SEPARATOR = re.compile(r"[。！？!?；;]+|\n+")
LIST_PREFIX = re.compile(r"^\s*(?:[①②③④⑤⑥⑦⑧⑨⑩]|\d+[.)、.]?)\s*")


@dataclass(frozen=True)
class CandidateEvaluationItem:
    sheet_name: str
    question: str
    answer: str


def generate_evaluation_dataset_from_excel(
    source_path: Path | str,
    *,
    dataset_name: str = "excel_knowledge_eval_v1",
    max_items: int = 12,
) -> dict[str, Any]:
    if max_items < 1:
        raise ValueError("max_items 必须大于 0。")

    source = Path(source_path)
    candidates = _select_diverse_candidates(
        _extract_candidates(read_xlsx_sheets(source)),
        max_items=max_items,
    )
    if not candidates:
        raise ValueError(
            f"未能从 {source} 中识别可用于评估的“问题/答案”行。"
        )

    return {
        "dataset_name": dataset_name,
        "source_document": source.name,
        "language": "zh-CN",
        "description": (
            f"从 {source.name} 自动抽取的 Excel 知识库评估集，用于验证 "
            "RAG 是否能检索到标准问答行并覆盖关键答案要点。"
        ),
        "evaluation_dimensions": [
            "检索证据命中",
            "答案关键点覆盖",
            "操作流程准确性",
            "数值与边界条件准确性",
        ],
        "items": [
            _candidate_to_item(index, candidate, source.name)
            for index, candidate in enumerate(candidates, start=1)
        ],
    }


def write_evaluation_dataset_from_excel(
    source_path: Path | str,
    output_path: Path | str,
    *,
    dataset_name: str = "excel_knowledge_eval_v1",
    max_items: int = 12,
) -> Path:
    dataset = generate_evaluation_dataset_from_excel(
        source_path,
        dataset_name=dataset_name,
        max_items=max_items,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return output


def _extract_candidates(
    sheets: tuple[SpreadsheetSheet, ...],
) -> list[CandidateEvaluationItem]:
    candidates: list[CandidateEvaluationItem] = []
    seen_questions: set[str] = set()

    for sheet in sheets:
        question_index, answer_indexes, start_row = _detect_columns(sheet)
        if question_index is None or not answer_indexes:
            continue

        for row in sheet.rows[start_row:]:
            question = _cell(row, question_index)
            answer = _first_non_empty_cell(row, answer_indexes)
            if not _is_valid_pair(question, answer):
                continue

            normalized_question = _normalize_space(question)
            if normalized_question in seen_questions:
                continue
            seen_questions.add(normalized_question)
            candidates.append(
                CandidateEvaluationItem(
                    sheet_name=sheet.title,
                    question=normalized_question,
                    answer=_normalize_answer(answer),
                )
            )

    return candidates


def _detect_columns(
    sheet: SpreadsheetSheet,
) -> tuple[int | None, tuple[int, ...], int]:
    if not sheet.rows:
        return None, (), 0

    header = tuple(_normalize_space(value) for value in sheet.rows[0])
    question_index = _find_header_index(header, QUESTION_HEADERS)
    answer_indexes = _find_header_indexes(header, ANSWER_HEADERS)
    if question_index is not None and answer_indexes:
        return question_index, answer_indexes, 1

    if len(sheet.rows[0]) >= 2:
        return 0, (1,), 0

    return None, (), 0


def _find_header_index(
    header: tuple[str, ...],
    names: tuple[str, ...],
) -> int | None:
    indexes = _find_header_indexes(header, names)
    return indexes[0] if indexes else None


def _find_header_indexes(
    header: tuple[str, ...],
    names: tuple[str, ...],
) -> tuple[int, ...]:
    exact_matches = [
        index
        for name in names
        for index, value in enumerate(header)
        if value == name
    ]
    if exact_matches:
        return tuple(exact_matches)
    return tuple(
        index
        for name in names
        for index, value in enumerate(header)
        if name in value
    )


def _select_diverse_candidates(
    candidates: list[CandidateEvaluationItem],
    *,
    max_items: int,
) -> list[CandidateEvaluationItem]:
    grouped: dict[str, list[CandidateEvaluationItem]] = {}
    for candidate in candidates:
        grouped.setdefault(candidate.sheet_name, []).append(candidate)

    selected: list[CandidateEvaluationItem] = []
    group_names = list(grouped)
    position = 0
    while len(selected) < max_items:
        added = False
        for group_name in group_names:
            group = grouped[group_name]
            if position < len(group):
                selected.append(group[position])
                added = True
                if len(selected) == max_items:
                    break
        if not added:
            break
        position += 1
    return selected


def _candidate_to_item(
    index: int,
    candidate: CandidateEvaluationItem,
    source_name: str,
) -> dict[str, Any]:
    key_points = _key_points(candidate.answer)
    return {
        "id": f"excel_{index:03d}",
        "question": candidate.question,
        "reference_answer": candidate.answer,
        "key_points": key_points,
        "relevant_evidence": [
            {
                "source": source_name,
                "quote": _evidence_quote(candidate.answer, key_points),
            }
        ],
        "difficulty": _difficulty(candidate.answer, key_points),
        "question_type": f"{candidate.sheet_name} / Excel 问答",
        "eval_focus": (
            f"检索 Excel「{candidate.sheet_name}」工作表中的标准问答行，"
            "并覆盖答案中的关键操作、数值或边界条件。"
        ),
    }


def _key_points(answer: str) -> list[str]:
    points = []
    for raw_segment in SEGMENT_SEPARATOR.split(answer):
        segment = LIST_PREFIX.sub("", raw_segment).strip(" \t*_`")
        segment = _normalize_space(segment)
        if len(segment) >= 6:
            points.append(segment[:120])
        if len(points) == 4:
            break

    if not points:
        points.append(answer[:120])
    return points


def _evidence_quote(answer: str, key_points: list[str]) -> str:
    if len(answer) <= 180:
        return answer
    return key_points[0]


def _difficulty(answer: str, key_points: list[str]) -> str:
    if len(answer) >= 240 or len(key_points) >= 4:
        return "hard"
    if len(answer) >= 100 or len(key_points) >= 3:
        return "medium"
    return "easy"


def _is_valid_pair(question: str, answer: str) -> bool:
    if len(_normalize_space(question)) < 6:
        return False
    if len(_normalize_space(answer)) < 10:
        return False
    if _normalize_space(question) in QUESTION_HEADERS:
        return False
    return True


def _cell(row: tuple[str, ...], index: int) -> str:
    return row[index] if index < len(row) else ""


def _first_non_empty_cell(row: tuple[str, ...], indexes: tuple[int, ...]) -> str:
    for index in indexes:
        value = _cell(row, index).strip()
        if value:
            return value
    return ""


def _normalize_answer(value: str) -> str:
    lines = [_normalize_space(line) for line in value.splitlines()]
    return "\n".join(line for line in lines if line)


def _normalize_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a RAG evaluation dataset from an XLSX file.",
    )
    parser.add_argument("--source", required=True, help="Path to the XLSX file.")
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write the generated evaluation JSON.",
    )
    parser.add_argument(
        "--dataset-name",
        default="excel_knowledge_eval_v1",
        help="Dataset name written into the JSON file.",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=12,
        help="Maximum number of evaluation cases to generate.",
    )
    args = parser.parse_args(argv)

    output = write_evaluation_dataset_from_excel(
        args.source,
        args.output,
        dataset_name=args.dataset_name,
        max_items=args.max_items,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
