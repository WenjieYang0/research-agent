# ruff: noqa: E501

import asyncio
import hashlib
import html
import os
import re
import uuid
import zipfile
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import pymupdf
from pydantic import BaseModel

from .config import Settings
from .repository import ResearchRepository

ExportFormat = Literal["md", "docx", "pdf"]
EXPORT_TEMPLATE_VERSION = "standard-v1"


class ReportExportResult(BaseModel):
    conversation_id: uuid.UUID
    report_version_id: uuid.UUID
    report_version: int
    format: ExportFormat
    template_version: str
    content_hash: str
    artifact_hash: str
    artifact_path: str
    byte_size: int
    cached: bool


@dataclass(frozen=True)
class InlineSpan:
    kind: Literal["text", "strong", "emphasis", "code", "link"]
    text: str
    url: str | None = None


@dataclass(frozen=True)
class MarkdownBlock:
    kind: Literal[
        "heading",
        "paragraph",
        "quote",
        "code",
        "list",
        "table",
        "rule",
    ]
    text: str = ""
    level: int = 0
    ordered: bool = False
    items: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()


_INLINE_PATTERN = re.compile(
    r"(?P<link>\[([^]\n]+)]\((https?://[^\s)]+)\))"
    r"|(?P<strong>\*\*([^*\n]+)\*\*)"
    r"|(?P<code>`([^`\n]+)`)"
    r"|(?P<emphasis>(?<!\*)\*([^*\n]+)\*(?!\*))"
)
_TABLE_SEPARATOR = re.compile(r"^:?-{3,}:?$")


class ReportExportService:
    """Render immutable Markdown reports without re-entering the Agent workflow."""

    def __init__(self, settings: Settings, repository: ResearchRepository) -> None:
        self._settings = settings
        self._repository = repository

    async def export(
        self,
        conversation_id: uuid.UUID,
        *,
        version: int | None = None,
        export_format: ExportFormat = "md",
    ) -> ReportExportResult:
        if export_format not in {"md", "docx", "pdf"}:
            raise ValueError(f"Unsupported export format: {export_format}")
        report = await self._repository.get_report_version(conversation_id, version)
        content_hash = hashlib.sha256(report.markdown.encode("utf-8")).hexdigest()
        directory = self._settings.artifacts_dir / str(conversation_id) / "exports"
        directory.mkdir(parents=True, exist_ok=True)
        filename = (
            f"report-v{report.version}-{EXPORT_TEMPLATE_VERSION}.{export_format}"
        )
        artifact_path = (directory / filename).resolve()
        artifacts_root = self._settings.artifacts_dir.resolve()
        if not artifact_path.is_relative_to(artifacts_root):
            raise RuntimeError("Resolved export path escaped the configured artifacts directory")

        cached = await self._repository.get_report_export(
            report.id,
            export_format,
            EXPORT_TEMPLATE_VERSION,
        )
        cache_metadata_matches = (
            cached is not None
            and cached.content_hash == content_hash
            and artifact_path.is_file()
            and artifact_path.stat().st_size == cached.byte_size
        )
        if cache_metadata_matches and cached is not None:
            artifact_hash = await asyncio.to_thread(_file_sha256, artifact_path)
        else:
            artifact_hash = ""
        if cached is not None and artifact_hash == cached.artifact_hash:
            return ReportExportResult(
                conversation_id=conversation_id,
                report_version_id=report.id,
                report_version=report.version,
                format=export_format,
                template_version=EXPORT_TEMPLATE_VERSION,
                content_hash=content_hash,
                artifact_hash=artifact_hash,
                artifact_path=str(artifact_path),
                byte_size=cached.byte_size,
                cached=True,
            )

        blocks = parse_markdown(report.markdown)
        temporary_path = artifact_path.with_name(
            f".{artifact_path.name}.{uuid.uuid4().hex}.tmp"
        )
        try:
            await asyncio.to_thread(
                _write_export_artifact,
                export_format,
                report.markdown,
                blocks,
                temporary_path,
                artifact_path,
                report.version,
                content_hash,
            )
        finally:
            temporary_path.unlink(missing_ok=True)

        byte_size = artifact_path.stat().st_size
        artifact_hash = await asyncio.to_thread(_file_sha256, artifact_path)
        await self._repository.save_report_export(
            report.id,
            export_format=export_format,
            template_version=EXPORT_TEMPLATE_VERSION,
            content_hash=content_hash,
            artifact_hash=artifact_hash,
            artifact_path=str(artifact_path),
            byte_size=byte_size,
        )
        return ReportExportResult(
            conversation_id=conversation_id,
            report_version_id=report.id,
            report_version=report.version,
            format=export_format,
            template_version=EXPORT_TEMPLATE_VERSION,
            content_hash=content_hash,
            artifact_hash=artifact_hash,
            artifact_path=str(artifact_path),
            byte_size=byte_size,
            cached=False,
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_export_artifact(
    export_format: ExportFormat,
    markdown: str,
    blocks: list[MarkdownBlock],
    temporary_path: Path,
    artifact_path: Path,
    report_version: int,
    content_hash: str,
) -> None:
    if export_format == "md":
        temporary_path.write_bytes(markdown.encode("utf-8"))
    elif export_format == "docx":
        temporary_path.write_bytes(
            render_docx(
                blocks,
                report_version=report_version,
                content_hash=content_hash,
            )
        )
    else:
        render_pdf(
            blocks,
            temporary_path,
            report_version=report_version,
            content_hash=content_hash,
        )
    os.replace(temporary_path, artifact_path)


def parse_markdown(markdown: str) -> list[MarkdownBlock]:
    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    blocks: list[MarkdownBlock] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("```"):
            index += 1
            code_lines: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += int(index < len(lines))
            blocks.append(MarkdownBlock(kind="code", text="\n".join(code_lines)))
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if heading:
            blocks.append(
                MarkdownBlock(
                    kind="heading",
                    text=heading.group(2),
                    level=len(heading.group(1)),
                )
            )
            index += 1
            continue
        if re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", line):
            blocks.append(MarkdownBlock(kind="rule"))
            index += 1
            continue
        if index + 1 < len(lines) and _is_table_header(line, lines[index + 1]):
            rows = [_split_table_row(line)]
            index += 2
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                rows.append(_split_table_row(lines[index]))
                index += 1
            width = max(len(row) for row in rows)
            normalized = tuple(tuple([*row, *([""] * (width - len(row)))]) for row in rows)
            blocks.append(MarkdownBlock(kind="table", rows=normalized))
            continue
        list_match = re.match(r"^\s*(?:(\d+)[.)]|[-+*])\s+(.+)$", line)
        if list_match:
            ordered = list_match.group(1) is not None
            items: list[str] = []
            while index < len(lines):
                match = re.match(r"^\s*(?:(\d+)[.)]|[-+*])\s+(.+)$", lines[index])
                if match is None or (match.group(1) is not None) != ordered:
                    break
                items.append(match.group(2).strip())
                index += 1
            blocks.append(MarkdownBlock(kind="list", ordered=ordered, items=tuple(items)))
            continue
        if re.match(r"^\s*>\s?", line):
            quote_lines: list[str] = []
            while index < len(lines) and re.match(r"^\s*>\s?", lines[index]):
                quote_lines.append(re.sub(r"^\s*>\s?", "", lines[index]).strip())
                index += 1
            blocks.append(MarkdownBlock(kind="quote", text=" ".join(quote_lines)))
            continue

        paragraph = [stripped]
        index += 1
        while index < len(lines) and lines[index].strip():
            candidate = lines[index]
            if _starts_new_block(lines, index):
                break
            paragraph.append(candidate.strip())
            index += 1
        blocks.append(MarkdownBlock(kind="paragraph", text=" ".join(paragraph)))
    return blocks


def _starts_new_block(lines: list[str], index: int) -> bool:
    line = lines[index]
    stripped = line.strip()
    return bool(
        stripped.startswith("```")
        or re.match(r"^(#{1,6})\s+", line)
        or re.fullmatch(r"\s*(?:-{3,}|\*{3,}|_{3,})\s*", line)
        or re.match(r"^\s*(?:(\d+)[.)]|[-+*])\s+", line)
        or re.match(r"^\s*>\s?", line)
        or (index + 1 < len(lines) and _is_table_header(line, lines[index + 1]))
    )


def _split_table_row(line: str) -> tuple[str, ...]:
    stripped = line.strip().strip("|")
    return tuple(cell.strip() for cell in stripped.split("|"))


def _is_table_header(header: str, separator: str) -> bool:
    if "|" not in header or "|" not in separator:
        return False
    cells = _split_table_row(separator)
    return bool(cells) and all(_TABLE_SEPARATOR.fullmatch(cell) for cell in cells)


def parse_inline(text: str) -> list[InlineSpan]:
    spans: list[InlineSpan] = []
    cursor = 0
    for match in _INLINE_PATTERN.finditer(text):
        if match.start() > cursor:
            spans.append(InlineSpan(kind="text", text=text[cursor : match.start()]))
        if match.group("link"):
            spans.append(InlineSpan(kind="link", text=match.group(2), url=match.group(3)))
        elif match.group("strong"):
            spans.append(InlineSpan(kind="strong", text=match.group(5)))
        elif match.group("code"):
            spans.append(InlineSpan(kind="code", text=match.group(7)))
        else:
            spans.append(InlineSpan(kind="emphasis", text=match.group(9)))
        cursor = match.end()
    if cursor < len(text):
        spans.append(InlineSpan(kind="text", text=text[cursor:]))
    return spans or [InlineSpan(kind="text", text=text)]


def _safe_link(url: str | None) -> str | None:
    if not url:
        return None
    parts = urlsplit(url)
    return url if parts.scheme in {"http", "https"} and parts.netloc else None


def render_html(blocks: list[MarkdownBlock]) -> str:
    output = ["<article>"]
    for block in blocks:
        if block.kind == "heading":
            level = max(1, min(6, block.level))
            output.append(f"<h{level}>{_inline_html(block.text)}</h{level}>")
        elif block.kind == "paragraph":
            output.append(f"<p>{_inline_html(block.text)}</p>")
        elif block.kind == "quote":
            output.append(f"<blockquote>{_inline_html(block.text)}</blockquote>")
        elif block.kind == "code":
            output.append(f"<pre><code>{html.escape(block.text)}</code></pre>")
        elif block.kind == "rule":
            output.append("<hr>")
        elif block.kind == "list":
            tag = "ol" if block.ordered else "ul"
            items = "".join(f"<li>{_inline_html(item)}</li>" for item in block.items)
            output.append(f"<{tag}>{items}</{tag}>")
        elif block.kind == "table" and block.rows:
            header_row, *body_rows = block.rows
            head = "".join(f"<th>{_inline_html(cell)}</th>" for cell in header_row)
            body = "".join(
                "<tr>" + "".join(f"<td>{_inline_html(cell)}</td>" for cell in row) + "</tr>"
                for row in body_rows
            )
            output.append(f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>")
    output.append("</article>")
    return "".join(output)


def _inline_html(text: str) -> str:
    output: list[str] = []
    for span in parse_inline(text):
        value = html.escape(span.text)
        if span.kind == "strong":
            output.append(f"<strong>{value}</strong>")
        elif span.kind == "emphasis":
            output.append(f"<em>{value}</em>")
        elif span.kind == "code":
            output.append(f"<code>{value}</code>")
        elif span.kind == "link" and (url := _safe_link(span.url)):
            output.append(f'<a href="{html.escape(url, quote=True)}">{value}</a>')
        else:
            output.append(value)
    return "".join(output)


def render_pdf(
    blocks: list[MarkdownBlock],
    path: Path,
    *,
    report_version: int,
    content_hash: str,
) -> None:
    raw_path = path.with_name(f".{path.name}.raw.pdf")
    normalized_path = path.with_name(f".{path.name}.normalized.pdf")
    positions: list[object] = []
    page = pymupdf.paper_rect("a4")
    content = pymupdf.Rect(page.x0 + 48, page.y0 + 48, page.x1 - 48, page.y1 - 54)

    def rectfn(_rect_number: int, _filled: object):
        return page, content, None

    css = """
        article { font-family: sans-serif; font-size: 10.5pt; line-height: 1.45; color: #172033; }
        h1 { font-size: 22pt; margin: 0 0 14pt; color: #102a43; }
        h2 { font-size: 16pt; margin: 16pt 0 7pt; color: #173f5f; }
        h3 { font-size: 13pt; margin: 12pt 0 5pt; color: #24527a; }
        h4, h5, h6 { font-size: 11pt; margin: 10pt 0 4pt; }
        p { margin: 0 0 7pt; }
        a { color: #0b63ce; text-decoration: underline; }
        blockquote { border-left: 3pt solid #9fb3c8; background: #f4f7fa; padding: 6pt 9pt; }
        code { font-family: monospace; background: #f1f3f5; }
        pre { font-family: monospace; font-size: 8.5pt; background: #f1f3f5; padding: 7pt; }
        table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; }
        th { background: #eaf0f6; font-weight: bold; }
        th, td { border: 0.6pt solid #9fb3c8; padding: 4pt; vertical-align: top; }
        li { margin-bottom: 3pt; }
        hr { color: #9fb3c8; margin: 10pt 0; }
    """
    try:
        story = pymupdf.Story(html=render_html(blocks), user_css=css, em=10.5)
        writer = pymupdf.DocumentWriter(raw_path)
        try:
            story.write(writer, rectfn, positionfn=positions.append)
        finally:
            writer.close()
        with pymupdf.open(raw_path) as document:
            pymupdf.Story.add_pdf_links(document, positions)
            document.set_metadata(
                {
                    "title": f"Research report v{report_version}",
                    "subject": (
                        f"template={EXPORT_TEMPLATE_VERSION}; content_sha256={content_hash}"
                    ),
                    "creator": "Evidence Research Agent deterministic export",
                    "producer": "PyMuPDF",
                    "creationDate": "D:20000101000000Z",
                    "modDate": "D:20000101000000Z",
                }
            )
            document.save(
                normalized_path,
                garbage=4,
                clean=True,
                deflate=True,
                deflate_images=True,
                deflate_fonts=True,
                no_new_id=True,
                reproducible=True,
            )
        os.replace(normalized_path, path)
    finally:
        raw_path.unlink(missing_ok=True)
        normalized_path.unlink(missing_ok=True)


_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_XML = "http://www.w3.org/XML/1998/namespace"
ET.register_namespace("w", _W)
ET.register_namespace("r", _R)


class _DocxBuilder:
    def __init__(self) -> None:
        self.document = ET.Element(f"{{{_W}}}document")
        self.body = ET.SubElement(self.document, f"{{{_W}}}body")
        self.links: list[tuple[str, str]] = []

    def add_paragraph(
        self,
        text: str,
        *,
        style: str | None = None,
        prefix: str = "",
        indent: int | None = None,
    ) -> None:
        paragraph = ET.SubElement(self.body, f"{{{_W}}}p")
        properties = ET.SubElement(paragraph, f"{{{_W}}}pPr")
        if style:
            ET.SubElement(properties, f"{{{_W}}}pStyle", {f"{{{_W}}}val": style})
        if indent is not None:
            ET.SubElement(properties, f"{{{_W}}}ind", {f"{{{_W}}}left": str(indent)})
        if prefix:
            self._add_run(paragraph, InlineSpan(kind="strong", text=prefix))
        for span in parse_inline(text):
            if span.kind == "link" and (url := _safe_link(span.url)):
                relationship_id = f"rId{len(self.links) + 2}"
                self.links.append((relationship_id, url))
                hyperlink = ET.SubElement(
                    paragraph,
                    f"{{{_W}}}hyperlink",
                    {f"{{{_R}}}id": relationship_id},
                )
                self._add_run(hyperlink, span, hyperlink=True)
            else:
                self._add_run(paragraph, span)

    def add_code(self, text: str) -> None:
        for line in text.split("\n") or [""]:
            self.add_paragraph(line, style="Code")

    def add_rule(self) -> None:
        self.add_paragraph("─" * 48, style="Rule")

    def add_table(self, rows: tuple[tuple[str, ...], ...]) -> None:
        table = ET.SubElement(self.body, f"{{{_W}}}tbl")
        properties = ET.SubElement(table, f"{{{_W}}}tblPr")
        ET.SubElement(
            properties,
            f"{{{_W}}}tblW",
            {f"{{{_W}}}w": "0", f"{{{_W}}}type": "auto"},
        )
        borders = ET.SubElement(properties, f"{{{_W}}}tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            ET.SubElement(
                borders,
                f"{{{_W}}}{edge}",
                {
                    f"{{{_W}}}val": "single",
                    f"{{{_W}}}sz": "4",
                    f"{{{_W}}}color": "9FB3C8",
                },
            )
        for row_number, row in enumerate(rows):
            row_element = ET.SubElement(table, f"{{{_W}}}tr")
            for cell in row:
                cell_element = ET.SubElement(row_element, f"{{{_W}}}tc")
                cell_properties = ET.SubElement(cell_element, f"{{{_W}}}tcPr")
                if row_number == 0:
                    ET.SubElement(
                        cell_properties,
                        f"{{{_W}}}shd",
                        {f"{{{_W}}}fill": "EAF0F6"},
                    )
                paragraph = ET.SubElement(cell_element, f"{{{_W}}}p")
                ET.SubElement(paragraph, f"{{{_W}}}pPr")
                for span in parse_inline(cell):
                    if span.kind == "link" and (url := _safe_link(span.url)):
                        relationship_id = f"rId{len(self.links) + 2}"
                        self.links.append((relationship_id, url))
                        hyperlink = ET.SubElement(
                            paragraph,
                            f"{{{_W}}}hyperlink",
                            {f"{{{_R}}}id": relationship_id},
                        )
                        self._add_run(hyperlink, span, hyperlink=True)
                    else:
                        self._add_run(paragraph, span, bold=row_number == 0)

    def finish(self) -> bytes:
        section = ET.SubElement(self.body, f"{{{_W}}}sectPr")
        ET.SubElement(
            section,
            f"{{{_W}}}pgSz",
            {f"{{{_W}}}w": "11906", f"{{{_W}}}h": "16838"},
        )
        ET.SubElement(
            section,
            f"{{{_W}}}pgMar",
            {
                f"{{{_W}}}top": "1134",
                f"{{{_W}}}right": "1134",
                f"{{{_W}}}bottom": "1134",
                f"{{{_W}}}left": "1134",
                f"{{{_W}}}header": "567",
                f"{{{_W}}}footer": "567",
                f"{{{_W}}}gutter": "0",
            },
        )
        return ET.tostring(self.document, encoding="utf-8", xml_declaration=True)

    @staticmethod
    def _add_run(
        parent: ET.Element,
        span: InlineSpan,
        *,
        bold: bool = False,
        hyperlink: bool = False,
    ) -> None:
        run = ET.SubElement(parent, f"{{{_W}}}r")
        properties = ET.SubElement(run, f"{{{_W}}}rPr")
        if bold or span.kind == "strong":
            ET.SubElement(properties, f"{{{_W}}}b")
        if span.kind == "emphasis":
            ET.SubElement(properties, f"{{{_W}}}i")
        if span.kind == "code":
            ET.SubElement(
                properties,
                f"{{{_W}}}rFonts",
                {
                    f"{{{_W}}}ascii": "Consolas",
                    f"{{{_W}}}hAnsi": "Consolas",
                    f"{{{_W}}}eastAsia": "Microsoft YaHei",
                },
            )
            ET.SubElement(properties, f"{{{_W}}}shd", {f"{{{_W}}}fill": "F1F3F5"})
        if hyperlink:
            ET.SubElement(properties, f"{{{_W}}}color", {f"{{{_W}}}val": "0563C1"})
            ET.SubElement(properties, f"{{{_W}}}u", {f"{{{_W}}}val": "single"})
        text = ET.SubElement(run, f"{{{_W}}}t", {f"{{{_XML}}}space": "preserve"})
        text.text = span.text


def render_docx(
    blocks: list[MarkdownBlock],
    *,
    report_version: int,
    content_hash: str,
) -> bytes:
    builder = _DocxBuilder()
    for block in blocks:
        if block.kind == "heading":
            builder.add_paragraph(
                block.text,
                style="Title" if block.level == 1 else f"Heading{min(4, block.level)}",
            )
        elif block.kind == "paragraph":
            builder.add_paragraph(block.text)
        elif block.kind == "quote":
            builder.add_paragraph(block.text, style="Quote")
        elif block.kind == "code":
            builder.add_code(block.text)
        elif block.kind == "rule":
            builder.add_rule()
        elif block.kind == "list":
            for index, item in enumerate(block.items, start=1):
                prefix = f"{index}. " if block.ordered else "• "
                builder.add_paragraph(item, prefix=prefix, indent=360)
        elif block.kind == "table" and block.rows:
            builder.add_table(block.rows)
    parts = {
        "[Content_Types].xml": _docx_content_types(),
        "_rels/.rels": _docx_package_relationships(),
        "word/document.xml": builder.finish(),
        "word/styles.xml": _docx_styles(),
        "word/_rels/document.xml.rels": _docx_document_relationships(builder.links),
        "docProps/core.xml": _docx_core_properties(report_version, content_hash),
        "docProps/app.xml": _docx_app_properties(),
    }
    output = BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name in sorted(parts):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o600 << 16
            archive.writestr(info, parts[name])
    return output.getvalue()


def _docx_content_types() -> bytes:
    return b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
  <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""


def _docx_package_relationships() -> bytes:
    return b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
  <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""


def _docx_document_relationships(links: list[tuple[str, str]]) -> bytes:
    rows = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
        '  <Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>',
    ]
    rows.extend(
        "  <Relationship "
        f'Id="{relationship_id}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" '
        f'Target="{html.escape(url, quote=True)}" TargetMode="External"/>'
        for relationship_id, url in links
    )
    rows.append("</Relationships>")
    return "\n".join(rows).encode("utf-8")


def _docx_styles() -> bytes:
    return b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Microsoft YaHei"/><w:sz w:val="21"/><w:szCs w:val="21"/></w:rPr></w:rPrDefault></w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:pPr><w:spacing w:after="120" w:line="300" w:lineRule="auto"/></w:pPr></w:style>
  <w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:after="240"/></w:pPr><w:rPr><w:b/><w:color w:val="102A43"/><w:sz w:val="44"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="Heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="240" w:after="100"/></w:pPr><w:rPr><w:b/><w:color w:val="173F5F"/><w:sz w:val="32"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="Heading 3"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="180" w:after="80"/></w:pPr><w:rPr><w:b/><w:color w:val="24527A"/><w:sz w:val="26"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Heading4"><w:name w:val="Heading 4"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:spacing w:before="140" w:after="60"/></w:pPr><w:rPr><w:b/><w:sz w:val="23"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:pPr><w:ind w:left="360"/><w:shd w:fill="F4F7FA"/></w:pPr><w:rPr><w:i/><w:color w:val="52667A"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Code"><w:name w:val="Code"/><w:basedOn w:val="Normal"/><w:pPr><w:ind w:left="240"/><w:shd w:fill="F1F3F5"/><w:spacing w:after="0"/></w:pPr><w:rPr><w:rFonts w:ascii="Consolas" w:hAnsi="Consolas" w:eastAsia="Microsoft YaHei"/><w:sz w:val="18"/></w:rPr></w:style>
  <w:style w:type="paragraph" w:styleId="Rule"><w:name w:val="Rule"/><w:basedOn w:val="Normal"/><w:rPr><w:color w:val="9FB3C8"/></w:rPr></w:style>
</w:styles>"""


def _docx_core_properties(report_version: int, content_hash: str) -> bytes:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <dc:title>Research report v{report_version}</dc:title>
  <dc:creator>Evidence Research Agent</dc:creator>
  <dc:subject>template={EXPORT_TEMPLATE_VERSION}; content_sha256={content_hash}</dc:subject>
  <cp:lastModifiedBy>Evidence Research Agent</cp:lastModifiedBy>
  <dcterms:created xsi:type="dcterms:W3CDTF">2000-01-01T00:00:00Z</dcterms:created>
  <dcterms:modified xsi:type="dcterms:W3CDTF">2000-01-01T00:00:00Z</dcterms:modified>
</cp:coreProperties>""".encode()


def _docx_app_properties() -> bytes:
    return b"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
  <Application>Evidence Research Agent</Application>
  <AppVersion>1.0</AppVersion>
</Properties>"""
