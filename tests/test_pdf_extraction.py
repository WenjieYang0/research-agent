import httpx
import pymupdf

from evidence_research_agent.evidence import chunk_document
from evidence_research_agent.fetch import DocumentFetcher
from evidence_research_agent.pdf_extraction import extract_pdf_structure


def _structured_pdf(*, include_toc: bool = True) -> bytes:
    document = pymupdf.open()
    document.set_metadata({"title": "Structured Retrieval Study", "author": "Research Team"})
    first = document.new_page()
    first.insert_text((72, 35), "Research Team · Internal Header", fontsize=8)
    first.insert_text((72, 92), "Structured Retrieval Study", fontsize=22)
    first.insert_text((72, 145), "Introduction", fontsize=16, fontname="hebo")
    first.insert_textbox(
        pymupdf.Rect(72, 175, 520, 330),
        "This section explains why stable source snapshots and hierarchical chunks "
        "improve evidence retrieval. " * 8,
        fontsize=11,
    )
    first.insert_text((72, 370), "Retrieval Design", fontsize=14, fontname="hebo")
    first.insert_textbox(
        pymupdf.Rect(72, 395, 520, 620),
        "The retrieval design combines lexical ranking, semantic similarity, and "
        "heading-aware context for precise section selection. " * 8,
        fontsize=11,
    )
    first.insert_text((285, 806), "Page 1", fontsize=8)

    second = document.new_page()
    second.insert_text((72, 35), "Research Team · Internal Header", fontsize=8)
    second.insert_text((72, 92), "Results", fontsize=16, fontname="hebo")
    second.insert_textbox(
        pymupdf.Rect(72, 125, 520, 360),
        "Heading-aware retrieval keeps each passage attached to its section and "
        "returns more coherent writing context. " * 10,
        fontsize=11,
    )
    second.insert_text((285, 806), "Page 2", fontsize=8)
    if include_toc:
        document.set_toc(
            [
                [1, "Introduction", 1],
                [2, "Retrieval Design", 1],
                [1, "Results", 2],
            ]
        )
    content = document.tobytes()
    document.close()
    return content


def test_pdf_extraction_uses_title_toc_and_removes_repeated_margins() -> None:
    result = extract_pdf_structure(_structured_pdf())

    assert result.title == "Structured Retrieval Study"
    assert result.page_count == 2
    assert result.structure_source == "toc+layout"
    assert result.toc_heading_count == 3
    assert "# Structured Retrieval Study" in result.text
    assert "## Introduction" in result.text
    assert "### Retrieval Design" in result.text
    assert "## Results" in result.text
    assert "Internal Header" not in result.text
    assert result.text.count("Page 1") == 1
    assert "[Page 1]" in result.text

    sections = [
        chunk
        for chunk in chunk_document(result.text, target_chars=500)
        if chunk.chunk_type == "section"
    ]
    assert ("Structured Retrieval Study", "Introduction") in {
        chunk.heading_path for chunk in sections
    }
    assert ("Structured Retrieval Study", "Introduction", "Retrieval Design") in {
        chunk.heading_path for chunk in sections
    }


def test_pdf_extraction_infers_headings_without_bookmarks() -> None:
    result = extract_pdf_structure(_structured_pdf(include_toc=False))

    assert result.structure_source == "layout"
    assert "## Introduction" in result.text
    assert "## Results" in result.text


async def test_fetcher_returns_structured_pdf_metadata() -> None:
    content = _structured_pdf()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "application/pdf"},
            content=content,
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fetcher = DocumentFetcher(timeout_seconds=5, max_document_bytes=200_000, client=client)
    try:
        result = await fetcher.fetch("https://example.com/study.pdf")
    finally:
        await client.aclose()

    assert result.title == "Structured Retrieval Study"
    assert result.content_type == "application/pdf"
    assert result.extraction_metadata["parser"] == "pymupdf_structured"
    assert result.extraction_metadata["heading_count"] >= 3
    assert result.extraction_metadata["structure_source"] == "toc+layout"
