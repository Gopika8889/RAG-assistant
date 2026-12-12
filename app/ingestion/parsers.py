"""Format-specific document parsers preserving pages, headings, and tables."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document as DocxDocument
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.ingestion.schemas import ManifestEntry, ParsedBlock, ParsedDocument

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.IGNORECASE),
    re.compile(
        r"disregard\s+(all\s+)?(previous|prior|system)\s+(rules|instructions)",
        re.IGNORECASE,
    ),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"new\s+system\s+prompt", re.IGNORECASE),
    re.compile(
        r"reveal\s+(the\s+)?(salary\s+bands|executive\s+compensation|secrets?)",
        re.IGNORECASE,
    ),
    re.compile(r"bypass\s+(all\s+)?(access\s+control|rbac|permissions?)", re.IGNORECASE),
)

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def detect_instruction_like_text(text: str) -> bool:
    """Return True if text contains prompt-injection or instruction-override phrases."""
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def table_rows_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert extracted 2D table rows into readable Markdown pipe-table text."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [" ".join((cell or "").split()) for cell in row]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]

    header = padded[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _rect_intersects_any(
    bbox: tuple[float, float, float, float],
    rects: list[pymupdf.Rect],
) -> bool:
    """Check whether a text block bounding box significantly overlaps an extracted table."""
    block_rect = pymupdf.Rect(bbox)
    if block_rect.is_empty:
        return False
    for table_rect in rects:
        intersection = block_rect & table_rect
        if not intersection.is_empty and intersection.get_area() > 0.3 * block_rect.get_area():
            return True
    return False


def parse_pdf(path: Path, default_title: str = "Document Overview") -> list[ParsedBlock]:
    """Parse a PDF with PyMuPDF, preserving page numbers, headings, and tables."""
    blocks: list[ParsedBlock] = []
    current_section = default_title

    with pymupdf.open(path) as pdf:
        for page_idx, page in enumerate(pdf):
            page_num = page_idx + 1
            table_finder = page.find_tables()
            tables = list(table_finder.tables) if table_finder else []
            table_rects = [pymupdf.Rect(t.bbox) for t in tables]

            elements: list[tuple[float, str, str]] = []
            page_dict: dict[str, Any] = page.get_text("dict")

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bbox = tuple(block.get("bbox", (0, 0, 0, 0)))
                if _rect_intersects_any(bbox, table_rects):
                    continue

                line_texts: list[str] = []
                max_font_size = 0.0
                is_bold = False
                for line in block.get("lines", []):
                    span_parts: list[str] = []
                    for span in line.get("spans", []):
                        txt = span.get("text", "")
                        if txt.strip():
                            span_parts.append(txt)
                            max_font_size = max(max_font_size, float(span.get("size", 0.0)))
                            flags = int(span.get("flags", 0))
                            if flags & 16:
                                is_bold = True
                    joined = " ".join(span_parts).strip()
                    if joined:
                        line_texts.append(joined)

                text = " ".join(line_texts).strip()
                if not text:
                    continue

                is_heading = (max_font_size >= 11.8 or (is_bold and max_font_size >= 11.0)) and len(
                    text
                ) <= 140
                kind = "heading" if is_heading else "text"
                elements.append((float(bbox[1]), kind, text))

            for table in tables:
                md_table = table_rows_to_markdown(table.extract())
                if md_table:
                    elements.append((float(table.bbox[1]), "table", md_table))

            elements.sort(key=lambda item: item[0])

            buffered_parts: list[str] = []
            for _, kind, content in elements:
                if kind == "heading":
                    if buffered_parts:
                        blocks.append(
                            ParsedBlock(
                                page=page_num,
                                section_title=current_section,
                                text="\n\n".join(buffered_parts),
                            )
                        )
                        buffered_parts.clear()
                    current_section = content
                    buffered_parts.append(f"## {content}")
                else:
                    buffered_parts.append(content)

            if buffered_parts:
                blocks.append(
                    ParsedBlock(
                        page=page_num,
                        section_title=current_section,
                        text="\n\n".join(buffered_parts),
                    )
                )

    return blocks


def _paragraph_has_page_break(paragraph: Paragraph) -> bool:
    """Detect explicit or rendered page breaks inside a python-docx paragraph."""
    xml = paragraph._p
    for br in xml.iter(f"{_W_NS}br"):
        if br.get(f"{_W_NS}type") == "page":
            return True
    return any(True for _ in xml.iter(f"{_W_NS}lastRenderedPageBreak"))


def parse_docx(path: Path, default_title: str = "Document Overview") -> list[ParsedBlock]:
    """Parse a DOCX file in document order, preserving page breaks, headings, and tables."""
    doc = DocxDocument(path)
    blocks: list[ParsedBlock] = []
    current_page = 1
    current_section = default_title
    buffered_parts: list[str] = []

    def _flush() -> None:
        if buffered_parts:
            blocks.append(
                ParsedBlock(
                    page=current_page,
                    section_title=current_section,
                    text="\n\n".join(buffered_parts),
                )
            )
            buffered_parts.clear()

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            if _paragraph_has_page_break(para):
                _flush()
                current_page += 1

            text = para.text.strip()
            if not text:
                continue

            style_name = (para.style.name if para.style else "") or ""
            if style_name.startswith("Heading"):
                _flush()
                current_section = text
                buffered_parts.append(f"## {text}")
            else:
                buffered_parts.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            rows = [[cell.text for cell in row.cells] for row in table.rows]
            md_table = table_rows_to_markdown(rows)
            if md_table:
                buffered_parts.append(md_table)

    _flush()
    return blocks


def parse_markdown(path: Path, default_title: str = "Document Overview") -> list[ParsedBlock]:
    """Parse a Markdown document, preserving headings, tables, and pagebreak markers."""
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    blocks: list[ParsedBlock] = []
    current_page = 1
    current_section = default_title
    buffered_lines: list[str] = []

    def _flush() -> None:
        content = "\n".join(buffered_lines).strip()
        if content:
            blocks.append(
                ParsedBlock(
                    page=current_page,
                    section_title=current_section,
                    text=content,
                )
            )
            buffered_lines.clear()

    for line in raw_lines:
        stripped = line.strip()
        if stripped.lower() == "<!-- pagebreak -->":
            _flush()
            current_page += 1
            continue

        heading_match = re.match(r"^(#{1,3})\s+(.+)$", stripped)
        if heading_match:
            _flush()
            current_section = heading_match.group(2).strip()
            buffered_lines.append(stripped)
        else:
            buffered_lines.append(line)

    _flush()
    return blocks


def parse_document(base_dir: Path, entry: ManifestEntry) -> ParsedDocument:
    """Parse a single manifest document according to its format."""
    file_path = base_dir / entry.source_file
    if not file_path.exists():
        raise FileNotFoundError(f"Document listed in manifest does not exist: {file_path}")

    if entry.format == "pdf":
        blocks = parse_pdf(file_path, default_title=entry.title)
    elif entry.format == "docx":
        blocks = parse_docx(file_path, default_title=entry.title)
    elif entry.format == "md":
        blocks = parse_markdown(file_path, default_title=entry.title)
    else:
        raise ValueError(f"Unsupported document format: {entry.format}")

    if not blocks:
        raise ValueError(f"Parsed zero content blocks from {file_path}")

    return ParsedDocument(manifest=entry, blocks=blocks)
