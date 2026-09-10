import re
import uuid
from collections import defaultdict
from dataclasses import dataclass

from .config import Settings
from .evidence import chunk_document, rank_chunks, render_chunk_for_retrieval
from .repository import (
    DocumentChunkView,
    EvidenceView,
    ResearchRepository,
    SourceDocumentView,
)
from .retrieval import HybridRetriever
from .schemas import (
    EvidenceCoverageMatrix,
    EvidenceCoverageQuestion,
    ResearchPlan,
    SearchQuery,
)
from .source_quality import assess_source_quality

WRITING_PARENT_TOKEN_LIMIT = 1000


@dataclass(frozen=True)
class ResearchBudget:
    max_iterations: int
    max_total_queries: int
    min_sources: int
    max_sources_per_iteration: int
    anchor_evidence_limit: int
    writing_chunk_limit: int
    chunks_per_source: int
    complexity: str = "standard"
    section_writing: bool = False
    freshness_sensitive: bool = False


def _legacy_document_chunk_views(document: SourceDocumentView) -> list[DocumentChunkView]:
    """Read-compatible fallback for snapshots created before DocumentChunk persistence."""
    generated = chunk_document(document.text)
    ids_by_ordinal = {
        chunk.ordinal: uuid.uuid5(
            document.snapshot_id,
            f"{chunk.strategy_version}:{chunk.ordinal}",
        )
        for chunk in generated
    }
    passages_by_parent: dict[int, list] = defaultdict(list)
    for chunk in generated:
        if chunk.chunk_type == "passage" and chunk.parent_ordinal is not None:
            passages_by_parent[chunk.parent_ordinal].append(chunk)
    neighbors: dict[int, tuple[uuid.UUID | None, uuid.UUID | None]] = {}
    for passages in passages_by_parent.values():
        ordered = sorted(passages, key=lambda item: item.sibling_index)
        for index, chunk in enumerate(ordered):
            neighbors[chunk.ordinal] = (
                ids_by_ordinal[ordered[index - 1].ordinal] if index > 0 else None,
                ids_by_ordinal[ordered[index + 1].ordinal]
                if index + 1 < len(ordered)
                else None,
            )
    return [
        DocumentChunkView(
            chunk_id=ids_by_ordinal[chunk.ordinal],
            snapshot_id=document.snapshot_id,
            source_id=document.source_id,
            title=document.title,
            url=document.url,
            fetched_at=document.fetched_at,
            ordinal=chunk.ordinal,
            strategy_version=chunk.strategy_version,
            chunk_type=chunk.chunk_type,
            parent_chunk_id=(
                ids_by_ordinal.get(chunk.parent_ordinal)
                if chunk.parent_ordinal is not None
                else None
            ),
            previous_chunk_id=neighbors.get(chunk.ordinal, (None, None))[0],
            next_chunk_id=neighbors.get(chunk.ordinal, (None, None))[1],
            sibling_index=chunk.sibling_index,
            passage_index=chunk.passage_index,
            heading_path=chunk.heading_path,
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            token_estimate=chunk.token_estimate,
            content_hash=chunk.content_hash,
            content=chunk.content,
            content_type=document.content_type,
        )
        for chunk in generated
    ]


def infer_research_budget(
    request: str,
    plan: ResearchPlan,
    settings: Settings,
    *,
    incremental: bool = False,
) -> ResearchBudget:
    if incremental:
        return ResearchBudget(
            max_iterations=1,
            max_total_queries=min(settings.max_total_search_queries, 3),
            min_sources=min(settings.max_sources_per_run, 4),
            max_sources_per_iteration=min(settings.max_sources_per_run, 5),
            anchor_evidence_limit=20,
            writing_chunk_limit=16,
            chunks_per_source=2,
            complexity="incremental",
        )
    text = " ".join(
        (
            request,
            plan.writing.length,
            plan.writing.deliverable,
            " ".join(plan.writing.structure),
        )
    ).lower()
    explicit_lengths = [int(value) for value in re.findall(r"(\d{2,5})\s*(?:字|words?)", text)]
    requested_length = max(explicit_lengths, default=0)
    breadth = max(len(plan.research_questions), len(plan.writing.structure))
    deep_markers = (
        "deep research",
        "comprehensive",
        "systematic",
        "in-depth",
        "深入",
        "全面",
        "系统",
        "综述",
        "论文",
    )


    short_markers = ("简短", "简洁", "以内", "brief", "short")
    explicit_deep = any(item in text for item in deep_markers)
    freshness_sensitive = any(
        item in text
        for item in ("最新", "近期", "今年", "趋势", "current", "latest", "recent", "trend")
    )
    deep = requested_length >= 1200 or (requested_length == 0 and (breadth >= 5 or explicit_deep))
    short = (
        0 < requested_length <= 800 or any(item in text for item in short_markers)
    ) and not deep
    if deep:
        level = 2
    elif short:
        level = 0
    else:
        level = 1
    max_iterations = min(settings.max_research_iterations, (2, 2, 3)[level])
    query_target = (4, 7, 12)[level]
    source_target = (4, 7, 12)[level]
    return ResearchBudget(
        max_iterations=max_iterations,
        max_total_queries=min(settings.max_total_search_queries, query_target),
        min_sources=min(settings.max_sources_per_run * max_iterations, source_target),
        max_sources_per_iteration=min(settings.max_sources_per_run, (5, 7, 8)[level]),
        anchor_evidence_limit=(18, 28, 40)[level],
        writing_chunk_limit=(18, 26, 36)[level],
        chunks_per_source=(3, 4, 5)[level],
        complexity=("focused", "standard", "deep")[level],
        section_writing=level == 2 and (requested_length >= 1800 or breadth >= 5),
        freshness_sensitive=freshness_sensitive,
    )


async def build_evidence_coverage_matrix(
    plan: ResearchPlan,
    evidence: list[EvidenceView],
    *,
    min_sources: int,
    research_queries: list[SearchQuery] | None = None,
    retriever: HybridRetriever | None = None,
    contradictions: list[str] | None = None,
    lexical_threshold: float = 0.04,
    semantic_threshold: float = 0.32,
    strong_source_threshold: float = 0.68,
) -> EvidenceCoverageMatrix:
    """Map research questions to independently saved sources without another model call."""
    queries = research_queries or list(plan.queries)
    questions = plan.research_questions or [plan.title]
    coverage: list[EvidenceCoverageQuestion] = []
    relevant_source_ids: set[uuid.UUID] = set()
    evidence_texts = [item.content for item in evidence]

    for question_number, question in enumerate(questions, start=1):
        mapped_queries = {
            item.query for item in queries if question_number in item.question_numbers
        }
        requirement_items = [
            (index, item.description)
            for index, item in enumerate(plan.requirements, start=1)
            if item.priority == "required" and question_number in item.question_numbers
        ]
        facets = requirement_items or [(question_number, question)]
        facet_sources: dict[int, set[uuid.UUID]] = {}
        facet_strong_sources: dict[int, set[uuid.UUID]] = {}
        best_scores: dict[int, float] = defaultdict(float)
        candidates: list[EvidenceView] = []
        for requirement_number, facet in facets:
            lexical_ranking = rank_chunks(facet, evidence_texts, len(evidence))
            lexical_scores = {ordinal: score for ordinal, _text, score in lexical_ranking}
            semantic_scores: list[float | None] = [None] * len(evidence)
            if retriever is not None and evidence:
                semantic_scores = await retriever.pair_similarities(
                    [(facet, item.content) for item in evidence]
                )
            matching_sources: set[uuid.UUID] = set()
            strong_matching_sources: set[uuid.UUID] = set()
            for index, item in enumerate(evidence):
                lexical = lexical_scores.get(index, 0.0)
                semantic = max(0.0, float(semantic_scores[index] or 0.0))
                relevance = max(lexical, semantic)
                best_scores[index] = max(best_scores[index], relevance)
                query_mismatch = bool(
                    item.query
                    and mapped_queries
                    and item.query not in mapped_queries
                )
                effective_lexical_threshold = (
                    max(0.08, lexical_threshold * 2)
                    if query_mismatch
                    else lexical_threshold
                )
                mapped_query_support = (
                    not requirement_items
                    and item.query in mapped_queries
                    and lexical >= lexical_threshold * 0.25
                )
                if (
                    lexical < effective_lexical_threshold
                    and semantic < semantic_threshold
                    and not mapped_query_support
                ):
                    continue
                matching_sources.add(item.source_id)
                if assess_source_quality(item.url, item.title).score >= strong_source_threshold:
                    strong_matching_sources.add(item.source_id)
                if item not in candidates:
                    candidates.append(item)
            facet_sources[requirement_number] = matching_sources
            facet_strong_sources[requirement_number] = strong_matching_sources

        by_source: dict[uuid.UUID, EvidenceView] = {}
        relevance_by_evidence_id = {
            item.evidence_id: best_scores.get(index, 0.0)
            for index, item in enumerate(evidence)
        }
        for item in sorted(
            candidates,
            key=lambda value: (
                relevance_by_evidence_id.get(value.evidence_id, 0.0),
                assess_source_quality(value.url, value.title).score,
                value.relevance_score,
            ),
            reverse=True,
        ):
            by_source.setdefault(item.source_id, item)
        strong_source_count = sum(
            assess_source_quality(item.url, item.title).score >= strong_source_threshold
            for item in by_source.values()
        )
        covered_requirements = [
            number
            for number, sources in facet_sources.items()
            if facet_strong_sources[number] or len(sources) >= 2
        ]
        requirement_ratio = len(covered_requirements) / len(facets) if facets else 0.0
        if requirement_ratio >= 1.0 and (strong_source_count >= 1 or len(by_source) >= 2):
            status = "sufficient"
        elif by_source:
            status = "weak"
        else:
            status = "missing"
        relevant_source_ids.update(by_source)
        coverage.append(
            EvidenceCoverageQuestion(
                question_number=question_number,
                question=question,
                status=status,
                independent_source_count=len(by_source),
                strong_source_count=strong_source_count,
                source_titles=[item.title for item in list(by_source.values())[:5]],
                mapped_queries=sorted(mapped_queries)[:8],
                top_relevance_score=max(best_scores.values(), default=0.0),
                requirement_count=len(facets),
                covered_requirement_count=len(covered_requirements),
                requirement_coverage_ratio=requirement_ratio,
                covered_requirement_numbers=covered_requirements,
            )
        )

    covered = sum(item.status == "sufficient" for item in coverage)
    ratio = covered / len(coverage) if coverage else (1.0 if evidence else 0.0)
    total_sources = len({item.source_id for item in evidence})
    return EvidenceCoverageMatrix(
        questions=coverage,
        total_source_count=total_sources,
        relevant_source_count=len(relevant_source_ids),
        covered_question_count=covered,
        coverage_ratio=ratio,
        sufficient=len(relevant_source_ids) >= min_sources and ratio >= 0.8,
        contradictions=(contradictions or [])[:6],
    )


async def assemble_research_evidence(
    repository: ResearchRepository,
    conversation_id: uuid.UUID,
    request: str,
    plan: ResearchPlan,
    anchors: list[EvidenceView],
    budget: ResearchBudget,
    *,
    required_source_urls: set[str] | None = None,
    retriever: HybridRetriever | None = None,
) -> list[EvidenceView]:
    if not anchors:
        return []
    by_source: defaultdict[uuid.UUID, list[EvidenceView]] = defaultdict(list)
    for item in anchors:
        by_source[item.source_id].append(item)
    required_source_urls = required_source_urls or set()
    required_source_ids = {
        source_id for source_id, items in by_source.items() if items[0].url in required_source_urls
    }
    ranked_source_ids = sorted(
        by_source,
        key=lambda source_id: (
            0.6 * max(item.relevance_score for item in by_source[source_id])
            + 0.4
            * assess_source_quality(
                by_source[source_id][0].url, by_source[source_id][0].title
            ).score
        ),
        reverse=True,
    )
    source_limit = min(
        len(by_source),
        max(
            budget.min_sources,
            budget.max_sources_per_iteration,
            len(required_source_ids) + budget.max_sources_per_iteration,
        ),
    )
    selected_source_order = [
        source_id for source_id in ranked_source_ids if source_id in required_source_ids
    ]
    selected_source_order.extend(
        source_id for source_id in ranked_source_ids if source_id not in required_source_ids
    )
    selected_source_ids = set(selected_source_order[:source_limit])
    by_source = defaultdict(
        list,
        {
            source_id: items
            for source_id, items in by_source.items()
            if source_id in selected_source_ids
        },
    )
    stored_chunks = (
        await repository.list_document_chunks(
            conversation_id,
            source_ids=selected_source_ids,
            chunk_types={"section", "passage"},
        )
        if hasattr(repository, "list_document_chunks")
        else []
    )
    stored_source_ids = {chunk.source_id for chunk in stored_chunks}
    missing_source_ids = selected_source_ids - stored_source_ids
    if missing_source_ids:
        legacy_documents = await repository.list_source_documents(
            conversation_id,
            source_ids=missing_source_ids,
        )
        stored_chunks.extend(
            chunk
            for document in legacy_documents
            for chunk in _legacy_document_chunk_views(document)
        )
    if not stored_chunks:
        return anchors[: budget.writing_chunk_limit]

    signals = [request, *plan.research_questions, *(item.query for item in plan.queries)]
    signals = [item for item in dict.fromkeys(signals) if item.strip()]
    chunks_by_id = {chunk.chunk_id: chunk for chunk in stored_chunks}
    candidates: list[tuple[float, DocumentChunkView]] = []
    for chunk in stored_chunks:
        if chunk.chunk_type != "passage":
            continue
        anchors_for_source = by_source[chunk.source_id]
        anchor_chunk_ids = {item.chunk_id for item in anchors_for_source if item.chunk_id}
        anchor_ordinals = {item.ordinal for item in anchors_for_source}
        lexical = max(
            (
                rank_chunks(
                    signal,
                    [chunk.content],
                    1,
                    titles=[" / ".join(chunk.heading_path)],
                )[0][2]
                for signal in signals
            ),
            default=0.0,
        )
        proximity = (
            0.3
            if chunk.chunk_id in anchor_chunk_ids or chunk.passage_index in anchor_ordinals
            else 0.15
            if chunk.previous_chunk_id in anchor_chunk_ids
            or chunk.next_chunk_id in anchor_chunk_ids
            else 0.0
        )
        title_score = rank_chunks(request, [chunk.title], 1)[0][2]
        authority = assess_source_quality(chunk.url, chunk.title).score
        candidates.append(
            (
                0.65 * lexical + proximity + 0.1 * title_score + 0.25 * authority,
                chunk,
            )
        )

    if retriever is not None and candidates:
        combined_signal = "\n".join(signals)
        hybrid = await retriever.rank(
            combined_signal,
            [
                render_chunk_for_retrieval(candidate[1].content, candidate[1].heading_path)
                for candidate in candidates
            ],
            min(len(candidates), max(budget.writing_chunk_limit * 2, 24)),
        )
        hybrid_scores = {item.ordinal: item.score for item in hybrid.items}
        candidates = [
            (
                0.35 * score + 0.65 * hybrid_scores.get(index, 0.0),
                chunk,
            )
            for index, (score, chunk) in enumerate(candidates)
        ]

    selected: dict[uuid.UUID, tuple[float, DocumentChunkView]] = {}
    per_source: defaultdict[uuid.UUID, int] = defaultdict(int)
    per_source_limit = budget.chunks_per_source
    if len(by_source) == 1:
        question_count = max(1, len(plan.research_questions))
        per_source_limit = min(
            budget.writing_chunk_limit,
            max(per_source_limit, question_count * 2),
        )

    def add(candidate: tuple[float, DocumentChunkView]) -> None:
        _score, chunk = candidate
        if (
            chunk.chunk_id in selected
            or per_source[chunk.source_id] >= per_source_limit
        ):
            return
        if len(selected) >= budget.writing_chunk_limit:
            return
        selected[chunk.chunk_id] = candidate
        per_source[chunk.source_id] += 1

    candidate_by_id = {candidate[1].chunk_id: candidate for candidate in candidates}
    ranked_by_question: list[list[tuple[float, DocumentChunkView]]] = []
    for question_number, question in enumerate(plan.research_questions, start=1):
        mapped_queries = [
            item.query for item in plan.queries if question_number in item.question_numbers
        ]
        question_signals = [question, *mapped_queries]
        if retriever is not None:
            question_result = await retriever.rank(
                "\n".join(question_signals),
                [
                    render_chunk_for_retrieval(item[1].content, item[1].heading_path)
                    for item in candidates
                ],
                min(4, len(candidates)),
            )
            question_ranked = [candidates[item.ordinal] for item in question_result.items]
        else:
            question_ranked = sorted(
                candidates,
                key=lambda item: max(
                    rank_chunks(signal, [item[1].content], 1)[0][2]
                    for signal in question_signals
                ),
                reverse=True,
            )
        ranked_by_question.append(question_ranked[:2])

    # Give every research question its best available context before adding a second
    # result or neighboring passages. This prevents early questions from exhausting a
    # single source's allowance when one long document covers several requested facets.
    for rank_position in range(2):
        for question_ranked in ranked_by_question:
            if rank_position >= len(question_ranked):
                continue
            candidate = question_ranked[rank_position]
            score, chunk = candidate
            parent = chunks_by_id.get(chunk.parent_chunk_id) if chunk.parent_chunk_id else None
            if (
                parent is not None
                and parent.heading_path
                and parent.token_estimate <= WRITING_PARENT_TOKEN_LIMIT
            ):
                add((score + 0.1, parent))
            else:
                add(candidate)

    # Oversized parents stay as passages; add a small local window only after question
    # coverage has been allocated so the writer still sees the surrounding argument.
    for question_ranked in ranked_by_question:
        if not question_ranked:
            continue
        score, chunk = question_ranked[0]
        parent = chunks_by_id.get(chunk.parent_chunk_id) if chunk.parent_chunk_id else None
        if (
            parent is not None
            and parent.heading_path
            and parent.token_estimate <= WRITING_PARENT_TOKEN_LIMIT
        ):
            continue
        for neighbor_id in (chunk.previous_chunk_id, chunk.next_chunk_id):
            neighbor = candidate_by_id.get(neighbor_id)
            if neighbor is not None:
                add((score, neighbor[1]))

    for candidate in sorted(candidates, key=lambda item: item[0], reverse=True):
        add(candidate)
        if len(selected) >= budget.writing_chunk_limit:
            break

    expanded: list[EvidenceView] = []
    for score, chunk in sorted(
        selected.values(), key=lambda item: item[0], reverse=True
    ):
        anchor = by_source[chunk.source_id][0]
        expanded.append(
            EvidenceView(
                evidence_id=anchor.evidence_id,
                source_id=chunk.source_id,
                title=chunk.title,
                url=chunk.url,
                fetched_at=chunk.fetched_at,
                content=chunk.content,
                relevance_score=score,
                query=anchor.query,
                ordinal=chunk.passage_index,
                content_type=chunk.content_type,
                content_hash=chunk.content_hash,
                snapshot_id=chunk.snapshot_id,
                chunk_id=chunk.chunk_id,
                parent_chunk_id=chunk.parent_chunk_id,
                chunk_type=chunk.chunk_type,
                heading_path=chunk.heading_path,
                sibling_index=chunk.sibling_index,
                strategy_version=chunk.strategy_version,
            )
        )
    return expanded or anchors[: budget.writing_chunk_limit]
