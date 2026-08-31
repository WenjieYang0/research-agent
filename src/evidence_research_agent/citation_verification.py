import re
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from .schemas import ExtractedClaim

_CITATION_PATTERN = re.compile(r"\[(\d+)]")
_SENTENCE = re.compile(
    r".*?(?:[。！？!?](?:\s*\[\d+])*)|"
    r".*?[.;](?:\s*\[\d+])*(?=\s|$)|.+$"
)


@dataclass(frozen=True)
class ReferenceContext:
    number: int
    source_id: UUID
    title: str
    url: str
    fetched_at: datetime
    snippets: tuple[str, ...]


def extract_claims(markdown: str) -> list[ExtractedClaim]:
    """Extract claims; paragraph-end citations apply to the paragraph's claim cluster."""
    body = markdown.split("## 参考文献", 1)[0]
    claims: list[ExtractedClaim] = []
    ordinal = 0
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "```")):
            continue
        if re.fullmatch(r"\|?\s*:?-{3,}.*", line):
            continue
        line = re.sub(r"^[-*+]\s+", "", line)
        line = re.sub(r"^\d+[.)]\s+", "", line)
        segments = [part.strip() for part in _SENTENCE.findall(line) if part.strip()]
        paragraph_citations = (
            sorted({int(value) for value in _CITATION_PATTERN.findall(segments[-1])})
            if segments
            else []
        )
        for segment in segments:
            plain = re.sub(r"[`*_>|]", "", segment).strip()
            plain_without_citations = _CITATION_PATTERN.sub("", plain).strip()
            minimum_length = 4 if re.search(r"[\u3400-\u9fff]", plain_without_citations) else 8
            if len(plain_without_citations) < minimum_length:
                continue
            ordinal += 1
            citations = sorted({int(value) for value in _CITATION_PATTERN.findall(plain)})
            if not citations:
                citations = paragraph_citations
            claims.append(
                ExtractedClaim(
                    ordinal=ordinal,
                    text=plain_without_citations,
                    citations=citations,
                )
            )
    return claims


def report_body_character_count(markdown: str) -> int:
    body = markdown.split("## 参考文献", 1)[0]
    body = _CITATION_PATTERN.sub("", body)
    body = re.sub(r"[#*`>|_\-]", "", body)
    return len(re.sub(r"\s+", "", body))


def writing_quality_metrics(markdown: str) -> tuple[int, float, float, int]:
    body = markdown.split("## 参考文献", 1)[0]
    content_lines = [line.strip() for line in body.splitlines() if line.strip()]
    prose_lines = [line for line in content_lines if not line.startswith("#")]
    bullet_lines = [line for line in prose_lines if re.match(r"^(?:[-*+] |\d+[.)] )", line)]
    paragraphs = [
        part.strip()
        for part in re.split(r"\n\s*\n", body)
        if part.strip() and not part.lstrip().startswith("#")
    ]
    body_chars = max(1, report_body_character_count(markdown))
    citation_count = len(_CITATION_PATTERN.findall(body))
    lowered = body.lower()
    disclaimer_phrases = (
        "只基于所给证据",
        "只基于提供的证据",
        "工程推断，非源声明",
        "工程推断",
        "as an ai",
        "based only on the supplied evidence",
        "not independently verified",
    )
    return (
        len(paragraphs),
        len(bullet_lines) / max(1, len(prose_lines)),
        citation_count * 1000 / body_chars,
        sum(lowered.count(phrase) for phrase in disclaimer_phrases),
    )
