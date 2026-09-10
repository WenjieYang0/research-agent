import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import ceil

import pymupdf


@dataclass(frozen=True)
class PdfHeading:
    level: int
    title: str
    page_number: int


@dataclass(frozen=True)
class PdfExtraction:
    text: str
    title: str | None
    page_count: int
    body_font_size: float
    headings: tuple[PdfHeading, ...]
    toc_heading_count: int

    @property
    def structure_source(self) -> str:
        if self.toc_heading_count:
            return "toc+layout"
        if self.headings:
            return "layout"
        return "plain_text"


@dataclass(frozen=True)
class _PdfLine:
    page_number: int
    block_number: int
    text: str
    font_size: float
    bold: bool
    bbox: tuple[float, float, float, float]
    page_height: float


@dataclass(frozen=True)
class _TocEntry:
    level: int
    title: str
    normalized: str


_PAGE_NUMBER = re.compile(r"^(?:page\s+)?(?:[ivxlcdm]+|\d+)(?:\s+of\s+\d+)?$", re.I)
_NUMBERED_HEADING = re.compile(
    r"^(?P<number>\d+(?:\.\d+){0,4}|[IVXLC]+)[.)]?\s+(?P<title>\S.+)$",
    re.I,
)
_NAMED_HEADING = re.compile(
    r"^(?:"
    r"abstract|executive summary|introduction|background|related work|"
    r"methods?|methodology|materials and methods|results?|findings|discussion|"
    r"limitations?|conclusions?|recommendations?|references|bibliography|"
    r"acknowledg(?:e)?ments?|appendix(?:\s+[a-z0-9]+)?|"
    r"part\s+[a-z0-9]+(?::.*)?|chapter\s+[a-z0-9]+(?::.*)?"
    r")$",
    re.I,
)
_NON_HEADING = re.compile(
    r"^(?:fig(?:ure)?|table|equation|algorithm|source|note)\s*[.:]?\s*\d*",
    re.I,
)
_CONTROL_ROW = re.compile(r"^(?:govern|map|measure|manage)\s+\d+(?:\.\d+)?\s*:", re.I)
_INDEX_PAGE_TITLES = {"contents", "tableofcontents", "listoftables", "listoffigures"}


def extract_pdf_structure(content: bytes) -> PdfExtraction:
    """Convert a text PDF into page-aware Markdown with a stable heading hierarchy."""
    with pymupdf.open(stream=content, filetype="pdf") as document:
        if document.needs_pass:
            raise ValueError("Encrypted PDF requires a password")
        pages = [
            _extract_page_lines(page, page_number)
            for page_number, page in enumerate(document, start=1)
        ]
        repeated_margins = _repeated_margin_keys(pages)
        body_font_size = _infer_body_font_size(pages, repeated_margins)
        title = _document_title(document.metadata, pages, repeated_margins, body_font_size)
        toc = _toc_entries_by_page(document)
        text, headings, toc_heading_count = _render_markdown(
            pages,
            repeated_margins=repeated_margins,
            body_font_size=body_font_size,
            title=title,
            toc=toc,
        )
        return PdfExtraction(
            text=text,
            title=title,
            page_count=document.page_count,
            body_font_size=body_font_size,
            headings=tuple(headings),
            toc_heading_count=toc_heading_count,
        )


def _extract_page_lines(page: pymupdf.Page, page_number: int) -> list[_PdfLine]:
    result: list[_PdfLine] = []
    page_height = float(page.rect.height)
    blocks = page.get_text("dict", sort=True).get("blocks", [])
    for block_number, block in enumerate(blocks):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans = [span for span in line.get("spans", []) if span.get("text", "")]
            visible_spans = [span for span in spans if span.get("text", "").strip()]
            if not visible_spans:
                continue
            text = _normalize_pdf_text("".join(str(span.get("text", "")) for span in spans))
            if not text:
                continue
            font_size = max(float(span.get("size", 0.0)) for span in visible_spans)
            bold_characters = sum(
                len(str(span.get("text", "")))
                for span in visible_spans
                if _span_is_bold(span)
            )
            visible_characters = sum(
                len(str(span.get("text", "")).strip()) for span in visible_spans
            )
            bbox = tuple(float(value) for value in line.get("bbox", (0, 0, 0, 0)))
            result.append(
                _PdfLine(
                    page_number=page_number,
                    block_number=block_number,
                    text=text,
                    font_size=font_size,
                    bold=bold_characters >= max(1, visible_characters // 2),
                    bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                    page_height=page_height,
                )
            )
    return result


def _span_is_bold(span: dict) -> bool:
    font = str(span.get("font", "")).casefold()
    flags = int(span.get("flags", 0))
    bold_flag = int(getattr(pymupdf, "TEXT_FONT_BOLD", 16))
    return bool(flags & bold_flag) or any(
        marker in font for marker in ("bold", "black", "heavy", "semibold", "demi")
    )


def _normalize_pdf_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    text = text.replace("\ufb00", "ff").replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = re.sub(r"\s*\ufffd+C\s*", " — ", text)
    text = re.sub(r"(?<=\w)\ufffd+(?=(?:s|t|re|ve|ll|d|m)\b)", "’", text, flags=re.I)
    text = re.sub(r"(?<=\w)\ufffd+(?=\s|\w)", "’", text)
    text = text.replace("\ufffd", "")
    return re.sub(r"\s+", " ", text).strip()


def _margin_key(text: str) -> str:
    normalized = re.sub(r"\d+", "#", text.casefold())
    return re.sub(r"[^a-z\u3400-\u9fff#]+", " ", normalized).strip()


def _repeated_margin_keys(pages: list[list[_PdfLine]]) -> set[str]:
    if len(pages) < 2:
        return set()
    occurrences: defaultdict[str, set[int]] = defaultdict(set)
    for lines in pages:
        for line in lines:
            if len(line.text) > 120 or not (
                line.bbox[1] <= line.page_height * 0.12
                or line.bbox[3] >= line.page_height * 0.88
            ):
                continue
            key = _margin_key(line.text)
            if key:
                occurrences[key].add(line.page_number)
    minimum_pages = max(2, ceil(len(pages) * 0.3))
    return {key for key, page_numbers in occurrences.items() if len(page_numbers) >= minimum_pages}


def _is_repeated_margin(line: _PdfLine, keys: set[str]) -> bool:
    if not (
        line.bbox[1] <= line.page_height * 0.12
        or line.bbox[3] >= line.page_height * 0.88
    ):
        return False
    return _margin_key(line.text) in keys


def _infer_body_font_size(pages: list[list[_PdfLine]], repeated_margins: set[str]) -> float:
    weights: Counter[float] = Counter()
    for line in (line for page in pages for line in page):
        if _is_repeated_margin(line, repeated_margins) or _PAGE_NUMBER.fullmatch(line.text):
            continue
        size = round(line.font_size * 2) / 2
        weights[size] += min(160, max(1, len(line.text)))
    return weights.most_common(1)[0][0] if weights else 10.0


def _document_title(
    metadata: dict,
    pages: list[list[_PdfLine]],
    repeated_margins: set[str],
    body_font_size: float,
) -> str | None:
    metadata_title = _clean_title_candidate(str(metadata.get("title") or ""))
    if metadata_title:
        return metadata_title
    if not pages:
        return None
    candidates = [
        line
        for line in pages[0]
        if not _is_repeated_margin(line, repeated_margins)
        and not _PAGE_NUMBER.fullmatch(line.text)
        and 4 <= len(line.text) <= 180
        and line.bbox[1] <= line.page_height * 0.6
        and line.font_size >= body_font_size * 1.2
    ]
    if not candidates:
        return None
    largest = max(line.font_size for line in candidates)
    title_lines = [line.text for line in candidates if line.font_size >= largest - 0.6][:4]
    return _clean_title_candidate(" ".join(title_lines))


def _clean_title_candidate(value: str) -> str | None:
    title = re.sub(r"\s+", " ", value).strip(" ._-|")
    if not 4 <= len(title) <= 300:
        return None
    lowered = title.casefold()
    if lowered in {"untitled", "document", "microsoft word", "pdf"}:
        return None
    if lowered.endswith(".pdf") or lowered.startswith(("http://", "https://")):
        return None
    return title


def _toc_entries_by_page(document: pymupdf.Document) -> dict[int, list[_TocEntry]]:
    entries: defaultdict[int, list[_TocEntry]] = defaultdict(list)
    for item in document.get_toc(simple=True):
        if len(item) < 3:
            continue
        level, title, page_number = int(item[0]), _normalize_pdf_text(str(item[1])), int(item[2])
        if not title or not 1 <= page_number <= document.page_count:
            continue
        entries[page_number].append(
            _TocEntry(
                level=max(1, min(5, level)),
                title=title,
                normalized=_normalize_heading(title),
            )
        )
    return dict(entries)


def _normalize_heading(text: str) -> str:
    text = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", text.casefold())
    return re.sub(r"[^a-z0-9\u3400-\u9fff]+", "", text)


def _match_toc(line: _PdfLine, toc: dict[int, list[_TocEntry]]) -> _TocEntry | None:
    normalized = _normalize_heading(line.text)
    if len(normalized) < 3:
        return None
    for entry in toc.get(line.page_number, []):
        if normalized == entry.normalized:
            return entry
        shorter, longer = sorted((normalized, entry.normalized), key=len)
        if len(shorter) >= 8 and longer.startswith(shorter) and len(longer) - len(shorter) <= 24:
            return entry
    return None


def _render_markdown(
    pages: list[list[_PdfLine]],
    *,
    repeated_margins: set[str],
    body_font_size: float,
    title: str | None,
    toc: dict[int, list[_TocEntry]],
) -> tuple[str, list[PdfHeading], int]:
    prominent_sizes = sorted(
        {
            round(line.font_size, 1)
            for page in pages
            for line in page
            if line.font_size >= body_font_size * 1.12
            and not _is_repeated_margin(line, repeated_margins)
        },
        reverse=True,
    )
    parts: list[str] = []
    headings: list[PdfHeading] = []
    toc_heading_count = 0
    if title:
        parts.append(f"# {title}")

    for page_number, lines in enumerate(pages, start=1):
        parts.append(f"[Page {page_number}]")
        paragraph = ""
        paragraph_block: int | None = None
        index_page = _is_index_page(lines)

        def flush_paragraph() -> None:
            nonlocal paragraph, paragraph_block
            if paragraph.strip():
                parts.append(paragraph.strip())
            paragraph = ""
            paragraph_block = None

        for line in lines:
            if _is_repeated_margin(line, repeated_margins) or _PAGE_NUMBER.fullmatch(line.text):
                continue
            if page_number <= 3 and title:
                line_title = _normalize_heading(line.text)
                document_title = _normalize_heading(title)
                if line_title == document_title or (
                    len(line_title) >= 8 and line_title in document_title
                ):
                    continue
            toc_entry = _match_toc(line, toc)
            level = (
                None
                if index_page and toc_entry is None
                else _heading_level(
                    line,
                    body_font_size=body_font_size,
                    prominent_sizes=prominent_sizes,
                    toc_entry=toc_entry,
                    toc_available=bool(toc),
                )
            )
            if level is not None:
                flush_paragraph()
                heading_title = toc_entry.title if toc_entry is not None else line.text
                level = max(2, min(6, level))
                parts.append(f"{'#' * level} {heading_title}")
                headings.append(PdfHeading(level, heading_title, page_number))
                toc_heading_count += toc_entry is not None
                continue
            if paragraph and paragraph_block != line.block_number:
                flush_paragraph()
            paragraph = _join_pdf_lines(paragraph, line.text)
            paragraph_block = line.block_number
        flush_paragraph()

    text = "\n\n".join(part for part in parts if part.strip())
    return re.sub(r"\n{3,}", "\n\n", text).strip(), headings, toc_heading_count


def _is_index_page(lines: list[_PdfLine]) -> bool:
    return any(_normalize_heading(line.text) in _INDEX_PAGE_TITLES for line in lines)


def _heading_level(
    line: _PdfLine,
    *,
    body_font_size: float,
    prominent_sizes: list[float],
    toc_entry: _TocEntry | None,
    toc_available: bool,
) -> int | None:
    if toc_entry is not None:
        return toc_entry.level + 1
    text = line.text.strip()
    if not _looks_like_heading_text(text) or _CONTROL_ROW.match(text):
        return None
    numbered = _NUMBERED_HEADING.match(text)
    named = bool(_NAMED_HEADING.fullmatch(text))
    prominent = line.font_size >= body_font_size * 1.12
    all_caps = text.upper() == text and any(character.isalpha() for character in text)
    if numbered and (prominent or (line.bold and not toc_available)):
        number = numbered.group("number")
        depth = number.count(".") + 1 if number[0].isdigit() else 1
        return min(6, depth + 1)
    if named and (prominent or line.bold):
        return 2
    if not prominent or not (line.bold or all_caps or line.font_size >= body_font_size * 1.3):
        return None
    size = round(line.font_size, 1)
    rank = min(
        range(len(prominent_sizes)),
        key=lambda index: abs(prominent_sizes[index] - size),
        default=0,
    )
    return min(6, rank + 2)


def _looks_like_heading_text(text: str) -> bool:
    if not 2 <= len(text) <= 180 or _NON_HEADING.match(text):
        return False
    if text.endswith((".", "。", ";", "；", ",", "，")) and not _NAMED_HEADING.fullmatch(text):
        return False
    if len(re.findall(r"[.!?。！？]", text)) > 1:
        return False
    return True


def _join_pdf_lines(current: str, following: str) -> str:
    if not current:
        return following
    if current.endswith("-") and following[:1].islower():
        return current[:-1] + following
    if re.search(r"[\u3400-\u9fff]$", current) and re.match(r"^[\u3400-\u9fff]", following):
        return current + following
    return f"{current} {following}"
