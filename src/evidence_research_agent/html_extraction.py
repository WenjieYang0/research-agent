import html as html_lib
import re
from dataclasses import dataclass

import trafilatura
from lxml import html as lxml_html


@dataclass(frozen=True)
class HtmlHeading:
    level: int
    title: str


@dataclass(frozen=True)
class HtmlExtraction:
    text: str
    headings: tuple[HtmlHeading, ...]
    source_heading_count: int
    parser: str
    structure_source: str


_MARKDOWN_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)\s*$", re.MULTILINE)
_HEADING_MARKER = "ERA_STRUCT_HEADING_"


def extract_html_structure(html: str, *, title: str = "") -> HtmlExtraction:
    """Extract an article as Markdown while preserving semantic HTML headings."""
    marked_html, dom_headings = _mark_dom_headings(html)
    text = (
        trafilatura.extract(
            marked_html,
            output_format="markdown",
            include_comments=False,
            include_tables=True,
            favor_precision=True,
        )
        or ""
    )
    text = _restore_dom_headings(text, dom_headings)
    parser = "trafilatura_markdown"
    source_headings = _headings(text)

    if len(text.strip()) < 200:
        text = re.sub(
            r"<(?:script|style|noscript)\b[^>]*>.*?</(?:script|style|noscript)>",
            " ",
            html,
            flags=re.IGNORECASE | re.DOTALL,
        )
        text = html_lib.unescape(re.sub(r"<[^>]+>", " ", text))
        text = re.sub(r"\s+", " ", text).strip()
        parser = "html_text_fallback"
        source_headings = ()

    normalized_title = re.sub(r"\s+", " ", title).strip()
    if normalized_title and not any(heading.level == 1 for heading in source_headings):
        text = f"# {normalized_title}\n\n{text.strip()}"

    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    headings = _headings(text)
    if source_headings:
        structure_source = "dom_headings"
    elif normalized_title:
        structure_source = "document_title"
    else:
        structure_source = "plain_text"
    return HtmlExtraction(
        text=text,
        headings=headings,
        source_heading_count=len(source_headings),
        parser=parser,
        structure_source=structure_source,
    )


def _headings(markdown: str) -> tuple[HtmlHeading, ...]:
    return tuple(
        HtmlHeading(level=len(match.group(1)), title=match.group(2).strip())
        for match in _MARKDOWN_HEADING.finditer(markdown)
    )


def _mark_dom_headings(html: str) -> tuple[str, tuple[HtmlHeading, ...]]:
    try:
        tree = lxml_html.fromstring(html)
    except (TypeError, ValueError):
        return html, ()

    roots = tree.xpath("//article")
    if not roots:
        roots = tree.xpath("//main")
    if not roots:
        roots = tree.xpath('//*[@role="main"]')
    if not roots:
        roots = tree.xpath("//body")
    if not roots:
        return html, ()
    root = max(roots, key=lambda node: len(node.text_content()))

    headings: list[HtmlHeading] = []
    for node in root.xpath(".//h1|.//h2|.//h3|.//h4|.//h5|.//h6"):
        if any(
            parent.tag in {"aside", "footer", "header", "nav"}
            for parent in node.iterancestors()
        ):
            continue
        title = _clean_heading_title(node.text_content())
        if not title:
            continue
        headings.append(HtmlHeading(level=int(node.tag[1]), title=title))
        node.clear()
        node.tag = "p"
        node.text = f"{_HEADING_MARKER}{len(headings) - 1:04d}"
    return lxml_html.tostring(tree, encoding="unicode", method="html"), tuple(headings)


def _restore_dom_headings(
    markdown: str,
    dom_headings: tuple[HtmlHeading, ...],
) -> str:
    for index, heading in enumerate(dom_headings):
        marker = f"{_HEADING_MARKER}{index:04d}"
        markdown = re.sub(
            rf"(?m)^\s*{re.escape(marker)}\s*$",
            f"\n{'#' * heading.level} {heading.title}\n",
            markdown,
        )
    return markdown


def _clean_heading_title(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip(" *_`#¶§")
