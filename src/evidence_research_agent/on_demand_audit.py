import re
import uuid
from dataclasses import dataclass

from .citation_verification import extract_claims
from .config import Settings
from .evidence import rank_chunks, render_untrusted_source_data
from .llm import create_on_demand_audit_agent, parse_audit_judgments
from .repository import (
    DocumentChunkView,
    EvidenceView,
    ReportSpanView,
    ResearchRepository,
    SpanEvidenceView,
)
from .retrieval import HybridRetriever
from .schemas import (
    AuditEvidenceResult,
    AuditJudgment,
    AuditJudgmentBatch,
    AuditSupportStatus,
    OnDemandAuditResult,
    OnDemandClaimAudit,
)
from .structured_output import run_validated_output


@dataclass(frozen=True)
class _EvidenceCandidate:
    source_id: uuid.UUID
    chunk_id: uuid.UUID | None
    title: str
    url: str
    content: str
    relation: str


class OnDemandAuditService:
    """Explicit, bounded audit over the latest persisted report and Evidence Store."""

    def __init__(self, settings: Settings, repository: ResearchRepository) -> None:
        self._settings = settings
        self._repository = repository
        self._retriever = HybridRetriever(
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
            timeout_seconds=settings.retrieval_timeout_seconds,
            rerank_candidates=settings.rerank_candidates,
            enabled=settings.hybrid_retrieval_enabled,
            model_cache_dir=str(settings.embedding_cache_dir),
            embedding_store=repository,
        )

    async def audit(
        self,
        conversation_id: uuid.UUID,
        question: str,
    ) -> OnDemandAuditResult:
        question = question.strip()
        if len(question) < 3:
            raise ValueError("Audit question must contain at least 3 characters")
        report = await self._repository.get_latest_report(conversation_id)
        if report is None:
            raise ValueError("The conversation has no report to audit")
        if _requires_new_research(question):
            return OnDemandAuditResult(
                conversation_id=conversation_id,
                report_version=report.version,
                question=question,
                research_required=True,
                warnings=[
                    "该问题要求核验现实真实性、时效性或寻找独立来源；请显式发起 research。"
                ],
            )

        spans = await self._repository.ensure_report_spans(report.id)
        matched_spans = await _select_report_spans(
            question,
            spans,
            self._retriever,
            limit=3,
        )
        if not matched_spans:
            return OnDemandAuditResult(
                conversation_id=conversation_id,
                report_version=report.version,
                question=question,
                warnings=["当前报告中没有找到与问题相关的可审计片段。"],
            )
        claims = _select_claims(question, matched_spans, limit=5)
        if not claims:
            return OnDemandAuditResult(
                conversation_id=conversation_id,
                report_version=report.version,
                question=question,
                matched_report_spans=[span.text for span in matched_spans],
                warnings=["相关片段中没有识别出可独立核验的事实论断。"],
            )

        span_evidence = await self._repository.list_span_evidence(
            {span.span_id for span in matched_spans}
        )
        saved_evidence = await self._repository.list_evidence(conversation_id)
        document_chunks = await self._repository.list_document_chunks(
            conversation_id,
            chunk_types={"passage"},
        )
        reference_urls = _report_reference_urls(report.markdown)
        matched_citation_urls = {
            reference_urls[number]
            for span in matched_spans
            for number in span.citations
            if number in reference_urls
        }
        pool = await _build_evidence_pool(
            question,
            matched_spans,
            span_evidence,
            saved_evidence,
            document_chunks,
            self._retriever,
            priority_urls=matched_citation_urls,
            limit=8,
        )
        results = [
            _audit_claim(
                claim.text,
                claim.citations,
                _section_for_claim(claim.text, matched_spans),
                pool,
                reference_urls,
            )
            for claim in claims
        ]
        complex_ordinals = [
            index
            for index, result in enumerate(results, start=1)
            if result.support_status
            in {"jointly_supported", "partially_supported", "inferred"}
            and len(result.evidence) >= 2
        ]
        warnings: list[str] = []
        if complex_ordinals:
            try:
                judgments = await self._judge_complex_claims(results, complex_ordinals)
                for ordinal, judgment in judgments.items():
                    current = results[ordinal - 1]
                    results[ordinal - 1] = current.model_copy(
                        update={
                            "support_status": judgment.support_status,
                            "explanation": judgment.explanation,
                        }
                    )
            except Exception:
                warnings.append("复杂多来源关系使用确定性结果，未完成可选的轻量模型复核。")
        return OnDemandAuditResult(
            conversation_id=conversation_id,
            report_version=report.version,
            question=question,
            matched_report_spans=[span.text for span in matched_spans],
            claims=results,
            warnings=warnings,
        )

    async def _judge_complex_claims(
        self,
        claims: list[OnDemandClaimAudit],
        ordinals: list[int],
    ) -> dict[int, AuditJudgment]:
        blocks: list[str] = []
        for ordinal in ordinals:
            claim = claims[ordinal - 1]
            evidence = "\n\n".join(
                render_untrusted_source_data(
                    f"SOURCE: {item.title}\nURL: {item.url}\nEXCERPT: {item.excerpt}"
                )
                for item in claim.evidence
            )
            blocks.append(f"CLAIM {ordinal}: {claim.claim}\n{evidence}")
        result = await run_validated_output(
            create_on_demand_audit_agent(self._settings),
            "Judge every supplied claim and no others.\n\n" + "\n\n".join(blocks),
            lambda output: _validate_judgments(output, set(ordinals)),
            stage="on_demand_audit",
            max_structured_output_retries=0,
            max_network_retries=0,
            retry_backoff_seconds=self._settings.model_retry_backoff_seconds,
            request_timeout_seconds=min(45.0, self._settings.stage_timeout_seconds),
            trace_include_sensitive_data=bool(
                getattr(self._settings, "openai_trace_include_sensitive_data", False)
            ),
            max_input_tokens=max(
                1_000,
                self._settings.context_window_tokens
                - self._settings.fast_router_max_output_tokens
                - self._settings.context_safety_margin_tokens,
            ),
        )
        return {item.claim_ordinal: item for item in result.value.judgments}


async def _select_report_spans(
    question: str,
    spans: list[ReportSpanView],
    retriever: HybridRetriever,
    *,
    limit: int,
) -> list[ReportSpanView]:
    ranking = await retriever.rank(
        question,
        [f"{span.section_heading}\n{span.text}" for span in spans],
        min(limit, len(spans)),
    )
    return [
        spans[item.ordinal]
        for item in ranking.items
        if item.score > 0.0 or ranking.dense_used
    ]


def _select_claims(question: str, spans: list[ReportSpanView], *, limit: int):
    claims = extract_claims("\n\n".join(span.text for span in spans))
    ranking = rank_chunks(question, [claim.text for claim in claims], min(limit, len(claims)))
    return [claims[ordinal] for ordinal, _text, _score in ranking]


async def _build_evidence_pool(
    question: str,
    spans: list[ReportSpanView],
    mapped: list[SpanEvidenceView],
    saved: list[EvidenceView],
    chunks: list[DocumentChunkView],
    retriever: HybridRetriever,
    *,
    priority_urls: set[str],
    limit: int,
) -> list[_EvidenceCandidate]:
    candidates: list[_EvidenceCandidate] = [
        _EvidenceCandidate(
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            title=item.title,
            url=item.url,
            content=item.content,
            relation=item.mapping_type,
        )
        for item in mapped
        if item.content
    ]
    candidates.extend(
        _EvidenceCandidate(
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            title=item.title,
            url=item.url,
            content=item.content,
            relation="selected_evidence",
        )
        for item in saved
    )
    candidates.extend(
        _EvidenceCandidate(
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            title=item.title,
            url=item.url,
            content=item.content,
            relation="chunk_retrieval",
        )
        for item in chunks
    )
    unique: dict[tuple[uuid.UUID, uuid.UUID | None, str], _EvidenceCandidate] = {}
    for item in candidates:
        unique.setdefault((item.source_id, item.chunk_id, item.content), item)
    candidates = list(unique.values())
    priority = [
        item
        for item in candidates
        if item.relation == "direct_citation" or item.url in priority_urls
    ]
    selected: list[_EvidenceCandidate] = []
    per_source: dict[uuid.UUID, int] = {}
    for item in priority:
        if per_source.get(item.source_id, 0) >= 2:
            continue
        selected.append(item)
        per_source[item.source_id] = per_source.get(item.source_id, 0) + 1
        if len(selected) >= limit:
            break
    selected_keys = {(item.source_id, item.chunk_id, item.content) for item in selected}
    if len(selected) >= limit:
        return selected[:limit]
    remaining = [
        item
        for item in candidates
        if (item.source_id, item.chunk_id, item.content) not in selected_keys
    ]
    if not remaining:
        return selected
    signal = question + "\n" + "\n".join(span.text for span in spans)
    ranking = await retriever.rank(
        signal,
        [item.content for item in remaining],
        min(limit - len(selected), len(remaining)),
    )
    selected.extend(remaining[item.ordinal] for item in ranking.items)
    return selected


def _audit_claim(
    claim: str,
    citations: list[int],
    section: str,
    pool: list[_EvidenceCandidate],
    reference_urls: dict[int, str],
) -> OnDemandClaimAudit:
    direct_urls = {reference_urls[number] for number in citations if number in reference_urls}
    direct = [item for item in pool if item.url in direct_urls]
    candidates = direct or pool
    ranking = rank_chunks(claim, [item.content for item in candidates], min(3, len(candidates)))
    selected = [candidates[ordinal] for ordinal, _text, _score in ranking]
    scores = [score for _ordinal, _text, score in ranking]
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", claim))
    evidence_numbers = set(
        re.findall(r"\b\d+(?:\.\d+)?%?\b", "\n".join(item.content for item in selected))
    )
    numbers_match = claim_numbers.issubset(evidence_numbers)
    top_score = max(scores, default=0.0)
    joint_score = (
        rank_chunks(claim, ["\n".join(item.content for item in selected)], 1)[0][2]
        if selected
        else 0.0
    )
    if direct and top_score >= 0.16 and numbers_match:
        status: AuditSupportStatus = "directly_supported"
        explanation = "报告引用的单一来源片段直接覆盖了该论断的主要内容。"
    elif len(selected) >= 2 and joint_score >= 0.14 and numbers_match:
        status = "jointly_supported"
        explanation = "多个已保存证据片段合并后覆盖该论断，单一片段不足以完整表达。"
    elif not direct and top_score >= 0.12 and numbers_match:
        status = "inferred"
        explanation = "该论断可由相关证据综合推得，但报告没有给出直接对应的句内来源。"
    elif top_score >= 0.07 and (numbers_match or not claim_numbers):
        status = "partially_supported"
        explanation = "证据覆盖了论断的一部分，但仍有范围、条件或细节未被直接支持。"
    else:
        status = "unsupported"
        explanation = "在本次受限读取的已保存证据中，没有找到足够支撑。"
    evidence_results = [
        AuditEvidenceResult(
            source_id=item.source_id,
            chunk_id=item.chunk_id,
            title=item.title,
            url=item.url,
            excerpt=item.content[:900],
            relation=("direct_citation" if item in direct else item.relation),
        )
        for item in selected
    ]
    return OnDemandClaimAudit(
        claim=claim,
        report_section=section,
        support_status=status,
        explanation=explanation,
        evidence=evidence_results,
    )


def _section_for_claim(claim: str, spans: list[ReportSpanView]) -> str:
    matching = [span for span in spans if claim in span.text]
    return matching[0].section_heading if matching else ""


def _report_reference_urls(markdown: str) -> dict[int, str]:
    return {
        int(number): url
        for number, url in re.findall(
            r"(?m)^\[(\d+)]\s+\[[^\]]+]\((https?://[^)]+)\)",
            markdown,
        )
    }


def _validate_judgments(output: object, expected: set[int]) -> AuditJudgmentBatch:
    batch = parse_audit_judgments(output)
    actual = [item.claim_ordinal for item in batch.judgments]
    if set(actual) != expected or len(actual) != len(set(actual)):
        raise ValueError(
            f"Audit judgments must contain exactly claim ordinals {sorted(expected)}"
        )
    return batch


def _requires_new_research(question: str) -> bool:
    lowered = question.lower()
    markers = (
        "真实吗",
        "是否真实",
        "最新吗",
        "现在仍然",
        "独立来源",
        "重新搜索",
        "核实事实",
        "fact check",
        "still current",
        "independent source",
        "verify in reality",
    )
    return any(marker in lowered for marker in markers)
