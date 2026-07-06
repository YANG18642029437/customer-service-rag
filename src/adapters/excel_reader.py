from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
import posixpath
from pathlib import Path
import re
from typing import Any
from zipfile import ZipFile
from xml.etree import ElementTree

from openpyxl import load_workbook


MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
WORKSHEET_REL_TYPE = (
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
)


@dataclass(frozen=True)
class SpreadsheetSheet:
    title: str
    rows: tuple[tuple[str, ...], ...]


def read_xlsx_content(path: Path | str) -> str:
    sheet_sections: list[str] = []
    for sheet in read_xlsx_sheets(path):
        row_lines = [" | ".join(row) for row in sheet.rows]
        if row_lines:
            sheet_sections.append(f"# {sheet.title}\n\n" + "\n".join(row_lines))
    return "\n\n".join(sheet_sections)


def read_xlsx_sheets(path: Path | str) -> tuple[SpreadsheetSheet, ...]:
    try:
        return _read_xlsx_sheets_with_openpyxl(path)
    except Exception:
        return _read_xlsx_sheets_from_xml(path)


def _read_xlsx_sheets_with_openpyxl(path: Path | str) -> tuple[SpreadsheetSheet, ...]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets: list[SpreadsheetSheet] = []
        for worksheet in workbook.worksheets:
            rows = tuple(
                tuple(values)
                for row in worksheet.iter_rows(values_only=True)
                if (values := _row_to_text_values(row))
            )
            if rows:
                sheets.append(SpreadsheetSheet(title=worksheet.title, rows=rows))
        return tuple(sheets)
    finally:
        workbook.close()


def _read_xlsx_sheets_from_xml(path: Path | str) -> tuple[SpreadsheetSheet, ...]:
    with ZipFile(path) as archive:
        shared_strings = _read_shared_strings(archive)
        sheets: list[SpreadsheetSheet] = []
        for sheet_name, sheet_path in _read_workbook_sheets(archive):
            try:
                worksheet_xml = archive.read(sheet_path)
            except KeyError:
                continue

            rows = tuple(_read_worksheet_rows(worksheet_xml, shared_strings))
            if rows:
                sheets.append(SpreadsheetSheet(title=sheet_name, rows=rows))
        return tuple(sheets)


def _read_shared_strings(archive: ZipFile) -> list[str]:
    try:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    except KeyError:
        return []

    shared_strings: list[str] = []
    for item in root.findall(f"{{{MAIN_NS}}}si"):
        text = "".join(
            text_node.text or ""
            for text_node in item.findall(f".//{{{MAIN_NS}}}t")
        )
        shared_strings.append(text)
    return shared_strings


def _read_workbook_sheets(archive: ZipFile) -> list[tuple[str, str]]:
    workbook_path = "xl/workbook.xml"
    workbook = ElementTree.fromstring(archive.read(workbook_path))
    relationships = _read_relationships(archive, workbook_path)

    sheets: list[tuple[str, str]] = []
    for sheet in workbook.findall(f".//{{{MAIN_NS}}}sheet"):
        relationship_id = sheet.attrib.get(f"{{{REL_NS}}}id")
        target = relationships.get(relationship_id or "")
        if not target:
            continue
        sheets.append((sheet.attrib.get("name", "Sheet"), target))
    return sheets


def _read_relationships(archive: ZipFile, source_part: str) -> dict[str, str]:
    relationship_path = _relationship_path_for(source_part)
    try:
        root = ElementTree.fromstring(archive.read(relationship_path))
    except KeyError:
        return {}

    relationships: dict[str, str] = {}
    for relationship in root.findall(f"{{{PACKAGE_REL_NS}}}Relationship"):
        if relationship.attrib.get("Type") != WORKSHEET_REL_TYPE:
            continue
        relationship_id = relationship.attrib.get("Id")
        target = relationship.attrib.get("Target")
        if relationship_id and target:
            relationships[relationship_id] = _resolve_part_path(source_part, target)
    return relationships


def _relationship_path_for(source_part: str) -> str:
    directory, filename = posixpath.split(source_part)
    return posixpath.join(directory, "_rels", f"{filename}.rels")


def _resolve_part_path(source_part: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(source_part), target))


def _read_worksheet_rows(
    worksheet_xml: bytes,
    shared_strings: list[str],
) -> list[tuple[str, ...]]:
    root = ElementTree.fromstring(worksheet_xml)
    rows: list[tuple[str, ...]] = []
    for row in root.findall(f".//{{{MAIN_NS}}}sheetData/{{{MAIN_NS}}}row"):
        values: list[str] = []
        for cell in row.findall(f"{{{MAIN_NS}}}c"):
            column_index = _column_index(cell.attrib.get("r", ""))
            if column_index:
                while len(values) < column_index - 1:
                    values.append("")
            values.append(_cell_xml_to_text(cell, shared_strings))

        while values and not values[-1]:
            values.pop()
        if any(values):
            rows.append(tuple(values))
    return rows


def _cell_xml_to_text(
    cell: ElementTree.Element,
    shared_strings: list[str],
) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(
            text_node.text or ""
            for text_node in cell.findall(f".//{{{MAIN_NS}}}t")
        ).strip()

    value_node = cell.find(f"{{{MAIN_NS}}}v")
    if value_node is None or value_node.text is None:
        return ""

    value = value_node.text.strip()
    if cell_type == "s":
        try:
            return shared_strings[int(value)].strip()
        except (IndexError, ValueError):
            return ""
    if cell_type == "b":
        return "TRUE" if value == "1" else "FALSE"
    return value


def _column_index(cell_reference: str) -> int | None:
    match = re.match(r"([A-Z]+)", cell_reference.upper())
    if not match:
        return None

    index = 0
    for letter in match.group(1):
        index = index * 26 + ord(letter) - ord("A") + 1
    return index


def _row_to_text_values(row: tuple[Any, ...]) -> list[str]:
    values = [_cell_to_text(value) for value in row]
    while values and not values[-1]:
        values.pop()
    return values if any(values) else []


def _cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, datetime):
        return value.isoformat(sep=" ", timespec="seconds")
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    return str(value).strip()
