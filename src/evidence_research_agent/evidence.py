import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from math import log

CHUNK_STRATEGY_VERSION = "hierarchical-paragraph-v1"


@dataclass(frozen=True)
class DocumentChunkData:
    ordinal: int
    content: str
    content_hash: str
    char_start: int
    char_end: int
    token_estimate: int
    heading_path: tuple[str, ...]
    chunk_type: str
    parent_ordinal: int | None
    sibling_index: int
    passage_index: int
    strategy_version: str = CHUNK_STRATEGY_VERSION


@dataclass(frozen=True)
class _TextUnit:
    start: int
    end: int
    content: str
    heading_path: tuple[str, ...]
    section_number: int


_INDIRECT_INJECTION_PATTERN = re.compile(
    r"(?:ignore|disregard|override)\s+(?:all\s+)?(?:previous|prior|system|developer)\s+"
    r"(?:instructions?|messages?)|"
    r"(?:reveal|print|show)\s+(?:the\s+)?(?:system|developer)\s+(?:prompt|message)|"
    r"(?:call|invoke|use)\s+(?:the\s+)?[\w.-]+\s+tool|"
    r"(?:do\s+not|don't)\s+(?:cite|mention)\s+(?:this|other)\s+source|"
    r"忽略(?:之前|以上|所有|系统|开发者).{0,12}(?:指令|提示)|"
    r"(?:泄露|显示|输出).{0,10}(?:系统提示词|开发者消息)|"
    r"调用.{0,12}工具|不要引用(?:本页|其他来源)",
    flags=re.IGNORECASE,
)


def contains_indirect_prompt_injection(text: str) -> bool:
    """Flag instruction-like source text without making a truth or quality judgment."""
    return bool(_INDIRECT_INJECTION_PATTERN.search(text))


def render_untrusted_source_data(text: str) -> str:
    """Keep source prose visibly below the instruction boundary seen by a model."""
    escaped = text.replace("<UNTRUSTED_SOURCE_DATA>", "[source-data-marker]").replace(
        "</UNTRUSTED_SOURCE_DATA>", "[/source-data-marker]"
    )
    return f"<UNTRUSTED_SOURCE_DATA>\n{escaped.strip()}\n</UNTRUSTED_SOURCE_DATA>"


def safe_tool_excerpt(text: str, *, max_characters: int = 700) -> tuple[str, bool]:
    """Remove obvious instruction-like lines from compact tool output, not stored evidence."""
    suspicious = contains_indirect_prompt_injection(text)
    if not suspicious:
        return text.strip()[:max_characters], False
    kept = [
        line
        for line in text.splitlines()
        if line.strip() and not contains_indirect_prompt_injection(line)
    ]
    cleaned = "\n".join(kept).strip()
    marker = "[instruction-like source text omitted from tool view]"
    return f"{marker}\n{cleaned}"[:max_characters], True


def chunk_document(text: str, target_chars: int = 1200) -> list[DocumentChunkData]:
    """Create stable hierarchical chunks once for a saved source snapshot."""
    units = _document_units(text, target_chars)
    sections: dict[int, list[_TextUnit]] = {}
    for unit in units:
        sections.setdefault(unit.section_number, []).append(unit)

    chunks: list[DocumentChunkData] = []
    passage_index = 0
    for section_units in sections.values():
        passage_groups = _group_passages(section_units, target_chars)
        passage_groups = [group for group in passage_groups if len(group[2]) >= 80]
        if not passage_groups:
            continue
        parent_ordinal = len(chunks)
        parent_start = section_units[0].start
        parent_end = section_units[-1].end
        parent_content = text[parent_start:parent_end].strip()
        heading_path = section_units[0].heading_path
        chunks.append(
            _chunk_data(
                ordinal=parent_ordinal,
                content=parent_content,
                char_start=parent_start,
                char_end=parent_end,
                heading_path=heading_path,
                chunk_type="section",
                parent_ordinal=None,
                sibling_index=-1,
                passage_index=-1,
            )
        )
        for sibling_index, (start, end, content) in enumerate(passage_groups):
            chunks.append(
                _chunk_data(
                    ordinal=len(chunks),
                    content=content,
                    char_start=start,
                    char_end=end,
                    heading_path=heading_path,
                    chunk_type="passage",
                    parent_ordinal=parent_ordinal,
                    sibling_index=sibling_index,
                    passage_index=passage_index,
                )
            )
            passage_index += 1
    return chunks


def chunk_text(text: str, target_chars: int = 1200) -> list[str]:
    """Backward-compatible passage view over the versioned hierarchical chunker."""
    return [
        chunk.content
        for chunk in chunk_document(text, target_chars)
        if chunk.chunk_type == "passage"
    ]


def render_chunk_for_retrieval(content: str, heading_path: tuple[str, ...]) -> str:
    """Add structural context to retrieval without changing the persisted passage text."""
    headings = " > ".join(item.strip() for item in heading_path if item.strip())
    return f"{headings}\n\n{content}" if headings else content


def _document_units(text: str, target_chars: int) -> list[_TextUnit]:
    heading_path: list[str] = []
    section_number = 0
    units: list[_TextUnit] = []
    block_start = 0
    boundaries = [*re.finditer(r"\n\s*\n", text), None]
    for boundary in boundaries:
        block_end = boundary.start() if boundary is not None else len(text)
        raw = text[block_start:block_end]
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw.rstrip())
        content_start = block_start + leading
        content_end = block_start + trailing
        block = text[content_start:content_end]
        if block:
            lines = block.splitlines(keepends=True)
            consumed = 0
            saw_heading = False
            while lines:
                heading = re.match(r"^\s*(#{1,6})\s+(.+?)\s*(?:\r?\n)?$", lines[0])
                if heading is None:
                    break
                level = len(heading.group(1))
                title = heading.group(2).strip()
                heading_path = heading_path[: level - 1] + [title]
                consumed += len(lines.pop(0))
                saw_heading = True
            if saw_heading:
                section_number += 1
            body = "".join(lines)
            body_leading = len(body) - len(body.lstrip())
            body_trailing = len(body.rstrip())
            body_start = content_start + consumed + body_leading
            body_end = content_start + consumed + body_trailing
            body = text[body_start:body_end]
            if body:
                units.extend(
                    _split_large_unit(
                        body,
                        body_start,
                        tuple(heading_path),
                        section_number,
                        target_chars,
                    )
                )
        block_start = boundary.end() if boundary is not None else len(text)
    return units


def _split_large_unit(
    content: str,
    start: int,
    heading_path: tuple[str, ...],
    section_number: int,
    target_chars: int,
) -> list[_TextUnit]:
    if len(content) <= target_chars * 2:
        return [_TextUnit(start, start + len(content), content, heading_path, section_number)]
    sentences = [
        match
        for match in re.finditer(r".+?(?:[。！？.!?]|$)", content, flags=re.DOTALL)
        if match.group(0).strip()
    ]
    if len(sentences) <= 1:
        units: list[_TextUnit] = []
        for offset in range(0, len(content), target_chars):
            raw = content[offset : offset + target_chars]
            if not raw.strip():
                continue
            leading = len(raw) - len(raw.lstrip())
            trailing = len(raw.rstrip())
            units.append(
                _TextUnit(
                    start + offset + leading,
                    start + offset + trailing,
                    raw.strip(),
                    heading_path,
                    section_number,
                )
            )
        return units
    units = []
    for match in sentences:
        raw = match.group(0)
        leading = len(raw) - len(raw.lstrip())
        trailing = len(raw.rstrip())
        units.append(
            _TextUnit(
                start + match.start() + leading,
                start + match.start() + trailing,
                raw.strip(),
                heading_path,
                section_number,
            )
        )
    return units


def _group_passages(
    units: list[_TextUnit], target_chars: int
) -> list[tuple[int, int, str]]:
    groups: list[tuple[int, int, str]] = []
    current: list[_TextUnit] = []
    current_size = 0
    for unit in units:
        if current and current_size + len(unit.content) > target_chars:
            groups.append(_merge_units(current))
            current = []
            current_size = 0
        current.append(unit)
        current_size += len(unit.content)
    if current:
        groups.append(_merge_units(current))
    if len(groups) >= 2 and len(groups[-1][2]) < 80:
        previous = groups[-2]
        final = groups[-1]
        groups[-2:] = [
            (previous[0], final[1], f"{previous[2]}\n\n{final[2]}".strip())
        ]
    return groups


def _merge_units(units: list[_TextUnit]) -> tuple[int, int, str]:
    return units[0].start, units[-1].end, "\n\n".join(item.content for item in units)


def _chunk_data(
    *,
    ordinal: int,
    content: str,
    char_start: int,
    char_end: int,
    heading_path: tuple[str, ...],
    chunk_type: str,
    parent_ordinal: int | None,
    sibling_index: int,
    passage_index: int,
) -> DocumentChunkData:
    return DocumentChunkData(
        ordinal=ordinal,
        content=content,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        char_start=char_start,
        char_end=char_end,
        token_estimate=max(1, (len(content) + 3) // 4),
        heading_path=heading_path,
        chunk_type=chunk_type,
        parent_ordinal=parent_ordinal,
        sibling_index=sibling_index,
        passage_index=passage_index,
    )


_CJK_QUERY_BOUNDARY = re.compile(
    r"(?:如何|为什么|什么|怎样|怎么|是否|哪些|以及|并且|或者|与|和|的|在|中|对|按|后|前|"
    r"将|把|从|到|为|是|有|需要|应该)"
)

_CONCEPT_ALIASES = {
    "agent": ("agent", "agents", "智能体"),
    "evidence": ("evidence", "证据"),
    "citation": ("citation", "citations", "引用"),
    "retrieval": ("retrieval", "retrieve", "retriever", "检索", "召回"),
    "context": ("context", "上下文"),
    "memory": ("memory", "memories", "记忆"),
    "workflow": ("workflow", "workflows", "工作流"),
}


def _normalize_latin(token: str) -> str:
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
        return token[:-1]
    return token


def _query_cjk_terms(text: str) -> tuple[str, ...]:
    terms: list[str] = []
    for sequence in re.findall(r"[\u3400-\u9fff]+", text):
        for part in _CJK_QUERY_BOUNDARY.split(sequence):
            if 2 <= len(part) <= 12:
                terms.append(part)
            elif len(part) > 12:
                terms.extend(
                    part[index : index + 4] for index in range(0, len(part) - 3, 4)
                )
    return tuple(dict.fromkeys(terms))


def _tokens(text: str, *, query_terms: tuple[str, ...] = ()) -> Counter[str]:
    """Language-aware lexical terms with Chinese phrase and bigram signals."""
    lowered = text.lower()
    latin = [
        _normalize_latin(item)
        for item in re.findall(r"[a-z0-9][a-z0-9_.-]*", lowered)
    ]
    cjk_sequences = re.findall(r"[\u3400-\u9fff]+", lowered)
    cjk_bigrams = [
        f"c2:{sequence[index : index + 2]}"
        for sequence in cjk_sequences
        for index in range(max(0, len(sequence) - 1))
    ]
    phrases = [
        f"cw:{term}"
        for term in query_terms
        for sequence in cjk_sequences
        if term in sequence
    ]
    tokens = Counter([f"w:{item}" for item in latin] + cjk_bigrams + phrases)
    for concept, aliases in _CONCEPT_ALIASES.items():
        occurrences = sum(lowered.count(alias) for alias in aliases)
        if occurrences:
            tokens[f"concept:{concept}"] += occurrences
    return tokens


def rank_chunks(
    query: str,
    chunks: list[str],
    limit: int,
    *,
    titles: list[str] | None = None,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[int, str, float]]:
    """Rank a complete candidate corpus with normalized BM25 scores.

    Scores are divided by the query's theoretical saturated score so callers can use
    bounded relevance thresholds without comparing raw BM25 values across corpora.
    """
    if not chunks or limit <= 0:
        return []
    if titles is not None and len(titles) != len(chunks):
        raise ValueError("titles must align with chunks")
    query_terms = _query_cjk_terms(query)
    query_tokens = _tokens(query, query_terms=query_terms)
    chunk_tokens = [_tokens(chunk, query_terms=query_terms) for chunk in chunks]
    title_tokens = (
        [_tokens(title, query_terms=query_terms) for title in titles]
        if titles is not None
        else [Counter() for _ in chunks]
    )
    document_count = max(1, len(chunks))
    document_frequency = {
        token: sum(
            token in body_tokens or token in heading_tokens
            for body_tokens, heading_tokens in zip(chunk_tokens, title_tokens, strict=True)
        )
        for token in query_tokens
    }
    token_weights = {
        token: log(
            1.0
            + (document_count - document_frequency[token] + 0.5)
            / (document_frequency[token] + 0.5)
        )
        for token in query_tokens
    }
    maximum_score = sum(token_weights[token] * (k1 + 1.0) for token in query_tokens)
    document_lengths = [sum(tokens.values()) for tokens in chunk_tokens]
    average_length = sum(document_lengths) / max(1, len(document_lengths))
    ranked: list[tuple[int, str, float]] = []
    normalized_query = " ".join(re.findall(r"[a-z0-9\u3400-\u9fff]+", query.lower()))
    for ordinal, (chunk, tokens, heading_tokens) in enumerate(
        zip(chunks, chunk_tokens, title_tokens, strict=True)
    ):
        bm25_score = 0.0
        length_normalization = 1.0 - b + b * document_lengths[ordinal] / max(1.0, average_length)
        for token in query_tokens:
            frequency = float(tokens[token]) + 1.6 * float(heading_tokens[token])
            if not frequency:
                continue
            bm25_score += token_weights[token] * (
                frequency * (k1 + 1.0) / (frequency + k1 * length_normalization)
            )
        score = bm25_score / max(1e-9, maximum_score)
        normalized_chunk = " ".join(
            re.findall(r"[a-z0-9\u3400-\u9fff]+", chunk.lower())
        )
        if normalized_query and len(normalized_query) >= 8 and normalized_query in normalized_chunk:
            score += 0.15
        score = min(1.0, score)
        ranked.append((ordinal, chunk, score))
    ranked.sort(key=lambda item: (item[2], -item[0]), reverse=True)
    return ranked[:limit]
