from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

import pytest


def _write_minimal_docx(path: Path, text: str) -> None:
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml"
    ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>
"""
    relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
    Target="word/document.xml"/>
</Relationships>
"""
    document = f"""<?xml version="1.0" encoding="UTF-8"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body>
</w:document>
"""

    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document)


def _cell_ref(row_index: int, column_index: int) -> str:
    column_name = ""
    while column_index:
        column_index, remainder = divmod(column_index - 1, 26)
        column_name = chr(65 + remainder) + column_name
    return f"{column_name}{row_index}"


def _write_minimal_xlsx(
    path: Path,
    rows: list[list[str]],
    *,
    use_shared_strings: bool = False,
    with_invalid_styles: bool = False,
) -> None:
    worksheet_rows = []
    shared_strings: list[str] = []
    for row_index, row in enumerate(rows, start=1):
        cells = []
        for column_index, value in enumerate(row, start=1):
            if use_shared_strings:
                shared_strings.append(value)
                string_index = len(shared_strings) - 1
                cells.append(
                    f'<c r="{_cell_ref(row_index, column_index)}" t="s">'
                    f"<v>{string_index}</v></c>"
                )
            else:
                cells.append(
                    f'<c r="{_cell_ref(row_index, column_index)}" t="inlineStr">'
                    f"<is><t>{escape(value)}</t></is></c>"
                )
        worksheet_rows.append(f'<row r="{row_index}">{"".join(cells)}</row>')

    content_type_overrides = ""
    if use_shared_strings:
        content_type_overrides += """
  <Override PartName="/xl/sharedStrings.xml"
    ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>"""
    if with_invalid_styles:
        content_type_overrides += """
  <Override PartName="/xl/styles.xml"
    ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>"""
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml"
    ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>
  <Override PartName="/xl/worksheets/sheet1.xml"
    ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>
{content_type_overrides}
</Types>
""".format(content_type_overrides=content_type_overrides)
    relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
    Target="xl/workbook.xml"/>
</Relationships>
"""
    workbook = """<?xml version="1.0" encoding="UTF-8"?>
<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"
  xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <sheets>
    <sheet name="FAQ" sheetId="1" r:id="rId1"/>
  </sheets>
</workbook>
"""
    extra_relationships = ""
    if use_shared_strings:
        extra_relationships += """
  <Relationship Id="rId2"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings"
    Target="sharedStrings.xml"/>"""
    if with_invalid_styles:
        extra_relationships += """
  <Relationship Id="rId3"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles"
    Target="styles.xml"/>"""
    workbook_relationships = """<?xml version="1.0" encoding="UTF-8"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
    Target="worksheets/sheet1.xml"/>
{extra_relationships}
</Relationships>
""".format(extra_relationships=extra_relationships)
    worksheet = f"""<?xml version="1.0" encoding="UTF-8"?>
<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <sheetData>{"".join(worksheet_rows)}</sheetData>
</worksheet>
"""

    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", workbook_relationships)
        archive.writestr("xl/worksheets/sheet1.xml", worksheet)
        if use_shared_strings:
            shared_string_items = "".join(
                f"<si><t>{escape(value)}</t></si>" for value in shared_strings
            )
            archive.writestr(
                "xl/sharedStrings.xml",
                f"""<?xml version="1.0" encoding="UTF-8"?>
<sst count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}"
  xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  {shared_string_items}
</sst>
""",
            )
        if with_invalid_styles:
            archive.writestr(
                "xl/styles.xml",
                """<?xml version="1.0" encoding="UTF-8"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fills count="1"><fill/></fills>
</styleSheet>
""",
            )


def test_load_documents_supports_markdown_docx_and_xlsx(tmp_path):
    from src.adapters.legacy.document_reader import load_documents

    (tmp_path / "知识管理.md").write_text(
        "# 知识管理\n\n输入、处理和输出构成知识管理流程。",
        encoding="utf-8",
    )
    _write_minimal_docx(
        tmp_path / "时间管理.docx",
        "时间管理关注时间投入产出的持续优化。",
    )
    _write_minimal_xlsx(
        tmp_path / "售后知识库.xlsx",
        [
            ["问题", "答案"],
            ["商品破损怎么办", "签收后 48 小时内联系客服并提供照片。"],
        ],
    )
    (tmp_path / "ignored.txt").write_text("不应读取", encoding="utf-8")

    documents = load_documents(tmp_path)

    assert len(documents) == 3
    assert {doc.metadata["file_type"] for doc in documents} == {
        "md",
        "docx",
        "xlsx",
    }
    assert {doc.metadata["file_name"] for doc in documents} == {
        "知识管理.md",
        "时间管理.docx",
        "售后知识库.xlsx",
    }
    spreadsheet = next(
        doc for doc in documents if doc.metadata["file_name"] == "售后知识库.xlsx"
    )
    assert "FAQ" in spreadsheet.page_content
    assert "问题 | 答案" in spreadsheet.page_content
    assert "商品破损怎么办 | 签收后 48 小时内联系客服并提供照片。" in (
        spreadsheet.page_content
    )
    assert all(Path(doc.metadata["source"]).is_absolute() for doc in documents)


def test_read_xlsx_content_falls_back_when_styles_are_invalid(tmp_path):
    from src.adapters.excel_reader import read_xlsx_content

    _write_minimal_xlsx(
        tmp_path / "样式异常.xlsx",
        [
            ["问题", "答案"],
            ["样式异常时能否读取", "可以读取单元格文本。"],
        ],
        use_shared_strings=True,
        with_invalid_styles=True,
    )

    content = read_xlsx_content(tmp_path / "样式异常.xlsx")

    assert "问题 | 答案" in content
    assert "样式异常时能否读取 | 可以读取单元格文本。" in content


def test_split_documents_preserves_source_metadata(tmp_path):
    from src.adapters.legacy.document_reader import load_documents, split_documents

    (tmp_path / "学习.md").write_text(
        "第一段讲输入。" * 15 + "\n\n" + "第二段讲输出。" * 15,
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)
    chunks = split_documents(
        documents,
        chunk_size=80,
        chunk_overlap=10,
    )

    assert len(chunks) > 1
    assert all(chunk.metadata["file_name"] == "学习.md" for chunk in chunks)
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(
        range(len(chunks))
    )


def test_load_documents_rejects_empty_source_directory(tmp_path):
    from src.adapters.legacy.document_reader import load_documents

    with pytest.raises(ValueError, match="未找到"):
        load_documents(tmp_path)
