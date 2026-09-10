import hashlib
import ipaddress
import re
from urllib.parse import urlsplit, urlunsplit

import httpx
import trafilatura
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .html_extraction import extract_html_structure
from .pdf_extraction import extract_pdf_structure
from .schemas import FetchedDocument


def canonicalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise ValueError(f"Unsupported URL: {url}")
    host = parts.hostname.lower()
    port = parts.port
    netloc = host if port is None else f"{host}:{port}"
    path = parts.path or "/"
    return urlunsplit((parts.scheme.lower(), netloc, path, parts.query, ""))


def validate_public_url(url: str) -> str:
    canonical = canonicalize_url(url)
    host = urlsplit(canonical).hostname
    assert host is not None
    if host == "localhost" or host.endswith(".localhost"):
        raise ValueError("Local addresses are not allowed")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return canonical
    if not address.is_global:
        raise ValueError("Private or local IP addresses are not allowed")
    return canonical


def _html_title(html: str, fallback: str) -> str:
    metadata = trafilatura.extract_metadata(html)
    if metadata is not None and metadata.title:
        return metadata.title.strip()
    match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE | re.DOTALL)
    return re.sub(r"\s+", " ", match.group(1)).strip() if match else fallback


def _clean_title(title: str, fallback: str) -> str:
    normalized = re.sub(r"\s+", " ", title).strip()
    normalized = re.split(
        r"(?:DOI:\s*X+|Conference:\s*Make sure|CCS:\s*Security and privacy)",
        normalized,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" |-:")
    return (normalized or fallback)[:300]


def document_from_extracted_text(
    url: str,
    title_hint: str,
    text: str,
) -> FetchedDocument:
    canonical = validate_public_url(url)
    normalized = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(normalized) < 200:
        raise ValueError("Extracted document contains too little text")
    return FetchedDocument(
        url=canonical,
        title=_clean_title(title_hint, canonical),
        content_type="text/markdown",
        text=normalized,
        content_hash=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        extraction_metadata={
            "parser": "tavily_extract_fallback",
            "character_count": len(normalized),
        },
    )


def _looks_like_pdf(content: bytes) -> bool:
    return content.lstrip()[:5] == b"%PDF-"


class DocumentFetcher:
    def __init__(
        self,
        *,
        timeout_seconds: float,
        max_document_bytes: int,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_document_bytes = max_document_bytes
        self._client = client

    @retry(
        retry=retry_if_exception_type((httpx.TimeoutException, httpx.NetworkError)),
        stop=stop_after_attempt(2),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4),
        reraise=True,
    )
    async def fetch(self, url: str, title_hint: str = "") -> FetchedDocument:
        canonical = validate_public_url(url)
        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(
            timeout=httpx.Timeout(
                self._timeout_seconds,
                connect=min(8.0, self._timeout_seconds),
            ),
            follow_redirects=True,
            headers={"User-Agent": "EvidenceResearchAgent/0.1 (+local research project)"},
        )
        try:
            response = await client.get(canonical)
            response.raise_for_status()
            content = response.content
            if len(content) > self._max_document_bytes:
                raise ValueError(f"Document exceeds {self._max_document_bytes} bytes")

            content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
            final_url = canonicalize_url(str(response.url))
            metadata: dict[str, object]
            if (
                content_type == "application/pdf"
                or final_url.lower().endswith(".pdf")
                or _looks_like_pdf(content)
            ):
                extraction = extract_pdf_structure(content)
                text = extraction.text
                title = _clean_title(
                    title_hint or extraction.title or "",
                    final_url.rsplit("/", 1)[-1],
                )
                content_type = "application/pdf"
                metadata = {
                    "parser": "pymupdf_structured",
                    "structure_version": "pdf-layout-v1",
                    "structure_source": extraction.structure_source,
                    "page_count": extraction.page_count,
                    "body_font_size": extraction.body_font_size,
                    "heading_count": len(extraction.headings),
                    "toc_heading_count": extraction.toc_heading_count,
                    "outline": [
                        {
                            "level": heading.level,
                            "title": heading.title,
                            "page": heading.page_number,
                        }
                        for heading in extraction.headings[:100]
                    ],
                    "byte_count": len(content),
                }
            else:
                html = response.text
                extracted_metadata = trafilatura.extract_metadata(html)
                title = _clean_title(_html_title(html, title_hint or final_url), final_url)
                extraction = extract_html_structure(html, title=title)
                text = extraction.text
                content_type = content_type or "text/html"
                metadata = {
                    "parser": extraction.parser,
                    "structure_version": "html-dom-v1",
                    "structure_source": extraction.structure_source,
                    "heading_count": len(extraction.headings),
                    "source_heading_count": extraction.source_heading_count,
                    "outline": [
                        {"level": heading.level, "title": heading.title}
                        for heading in extraction.headings[:100]
                    ],
                    "byte_count": len(content),
                    "response_status": response.status_code,
                    **(
                        {"published_date": str(extracted_metadata.date)}
                        if extracted_metadata is not None and extracted_metadata.date
                        else {}
                    ),
                }

            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            if len(text) < 200:
                raise ValueError("Parsed document contains too little text")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            return FetchedDocument(
                url=final_url,
                title=title,
                content_type=content_type,
                text=text,
                content_hash=digest,
                extraction_metadata=metadata,
            )
        finally:
            if owns_client:
                await client.aclose()
