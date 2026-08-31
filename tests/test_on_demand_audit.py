from uuid import uuid4

from evidence_research_agent.on_demand_audit import (
    _audit_claim,
    _build_evidence_pool,
    _EvidenceCandidate,
    _requires_new_research,
)
from evidence_research_agent.repository import SpanEvidenceView, _extract_report_spans


def test_report_spans_preserve_heading_offsets_and_citations() -> None:
    markdown = """# Recovery

Workers resume leased tasks after a timeout [1].

## Risk

Idempotency limits duplicate writes [2].

## 参考文献

[1] [Recovery](https://example.com/recovery)
"""

    spans = _extract_report_spans(markdown)

    assert [item["section_heading"] for item in spans] == ["Recovery", "Risk"]
    assert [item["citations"] for item in spans] == [[1], [2]]
    assert markdown[spans[0]["char_start"] : spans[0]["char_end"]] == spans[0]["text"]


def test_direct_audit_uses_saved_cited_evidence() -> None:
    source_id = uuid4()
    chunk_id = uuid4()
    candidate = _EvidenceCandidate(
        source_id=source_id,
        chunk_id=chunk_id,
        title="Recovery specification",
        url="https://example.com/recovery",
        content="Workers resume leased tasks after a timeout.",
        relation="direct_citation",
    )

    result = _audit_claim(
        "Workers resume leased tasks after a timeout.",
        [1],
        "Recovery",
        [candidate],
        {1: candidate.url},
    )

    assert result.support_status == "directly_supported"
    assert result.evidence[0].chunk_id == chunk_id


def test_truth_or_freshness_verification_requires_explicit_research() -> None:
    assert _requires_new_research("这个结论现在仍然真实吗？请找独立来源")
    assert not _requires_new_research("报告中为什么说租约可以恢复？")


async def test_full_direct_evidence_pool_skips_unnecessary_neural_retrieval() -> None:
    mapped = [
        SpanEvidenceView(
            span_id=uuid4(),
            source_id=uuid4(),
            chunk_id=uuid4(),
            title=f"Source {index}",
            url=f"https://example.com/{index}",
            content=f"Direct evidence {index}",
            mapping_type="direct_citation",
            relevance_score=1.0,
        )
        for index in range(8)
    ]

    class RetrieverThatMustNotRun:
        async def rank(self, *_args, **_kwargs):
            raise AssertionError("bounded direct evidence already filled the pool")

    selected = await _build_evidence_pool(
        "why",
        [],
        mapped,
        [],
        [],
        RetrieverThatMustNotRun(),  # type: ignore[arg-type]
        priority_urls={item.url for item in mapped},
        limit=8,
    )

    assert len(selected) == 8
