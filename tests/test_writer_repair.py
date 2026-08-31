from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from evidence_research_agent.citation_verification import ReferenceContext
from evidence_research_agent.repository import EvidenceView
from evidence_research_agent.schemas import CitationCheck, ExtractedClaim
from evidence_research_agent.workflow import ResearchWorkflow, WrittenText, _fallback_research_plan


class FakeRepository:
    def __init__(self) -> None:
        self.repairs = []
        self.events = []

    async def record_model_usage(self, *_args, **_kwargs) -> None:
        pass

    async def record_writer_citation_retry(self, _run_id, stage, attempt, error) -> None:
        self.repairs.append((stage, attempt, error))

    async def set_phase(self, *_args, **_kwargs) -> None:
        pass

    async def record_retry(self, *_args, **_kwargs) -> None:
        pass

    async def record_event(self, _run_id, kind, _message, **kwargs) -> None:
        self.events.append((kind, kwargs.get("data", {})))


class FakeResult:
    def __init__(self, output: str) -> None:
        self.final_output = output
        self.context_wrapper = SimpleNamespace(
            usage=SimpleNamespace(requests=1, input_tokens=10, output_tokens=5, total_tokens=15)
        )

    def to_input_list(self):
        return [{"role": "assistant", "content": self.final_output}]


def evidence() -> list[EvidenceView]:
    return [
        EvidenceView(
            evidence_id=uuid4(),
            source_id=uuid4(),
            title="Official source",
            url="https://example.com/source",
            fetched_at=datetime.now(UTC),
            content="This source contains enough evidence text for the writer context. " * 5,
            relevance_score=1.0,
        )
    ]


async def test_writer_repairs_missing_citations(monkeypatch) -> None:
    outputs = iter([FakeResult("A factual report."), FakeResult("A factual report [1].")])

    async def runner(*_args, **_kwargs):
        return next(outputs)

    monkeypatch.setattr(
        "evidence_research_agent.workflow.create_answer_agent", lambda _settings: object()
    )
    monkeypatch.setattr("evidence_research_agent.workflow.Runner.run", runner)
    workflow = ResearchWorkflow.__new__(ResearchWorkflow)
    workflow._settings = SimpleNamespace(
        max_writer_citation_retries=2,
        max_model_network_retries=0,
        model_retry_backoff_seconds=0,
        stage_timeout_seconds=10,
    )
    workflow._repository = FakeRepository()

    written = await workflow._write(uuid4(), "Write a report", evidence(), answer_mode=True)

    assert written.quality_status == "verified"
    assert "[Official source]" in written.markdown
    assert len(workflow._repository.repairs) == 1


async def test_writer_saves_unverified_draft_after_repairs_exhausted(monkeypatch) -> None:
    async def runner(*_args, **_kwargs):
        return FakeResult("A factual report without citation.")

    monkeypatch.setattr(
        "evidence_research_agent.workflow.create_answer_agent", lambda _settings: object()
    )
    monkeypatch.setattr("evidence_research_agent.workflow.Runner.run", runner)
    workflow = ResearchWorkflow.__new__(ResearchWorkflow)
    workflow._settings = SimpleNamespace(
        max_writer_citation_retries=1,
        max_model_network_retries=0,
        model_retry_backoff_seconds=0,
        stage_timeout_seconds=10,
    )
    workflow._repository = FakeRepository()

    written = await workflow._write(uuid4(), "Write a report", evidence(), answer_mode=True)

    assert written.quality_status == "needs_revision"
    assert "未验证草稿" in written.markdown
    assert written.quality_warning is not None
    assert len(workflow._repository.repairs) == 1


async def test_incremental_writer_renumbers_display_citations_per_version(monkeypatch) -> None:
    async def runner(*_args, **_kwargs):
        return FakeResult("Updated factual report [7].")

    monkeypatch.setattr(
        "evidence_research_agent.workflow.create_answer_agent", lambda _settings: object()
    )
    monkeypatch.setattr("evidence_research_agent.workflow.Runner.run", runner)
    workflow = ResearchWorkflow.__new__(ResearchWorkflow)
    workflow._settings = SimpleNamespace(
        max_writer_citation_retries=0,
        max_model_network_retries=0,
        model_retry_backoff_seconds=0,
        stage_timeout_seconds=10,
    )
    workflow._repository = FakeRepository()
    source_url = evidence()[0].url

    written = await workflow._write(
        uuid4(),
        "Update the report",
        evidence(),
        answer_mode=True,
        preferred_reference_numbers={source_url: 7},
    )

    assert "[7]" not in written.markdown
    assert "[1]" in written.markdown
    assert list(written.references) == [1]


async def test_risk_verifier_failure_keeps_the_original_report(monkeypatch) -> None:
    async def unavailable(*_args, **_kwargs):
        raise TimeoutError("verifier timeout")

    monkeypatch.setattr(
        "evidence_research_agent.workflow.create_citation_verifier_agent",
        lambda _settings: object(),
    )
    monkeypatch.setattr(
        "evidence_research_agent.workflow.run_validated_output",
        unavailable,
    )
    source_id = uuid4()
    reference = ReferenceContext(
        number=1,
        source_id=source_id,
        title="Study",
        url="https://example.com/study",
        fetched_at=datetime.now(UTC),
        snippets=("The measured failure rate was 10%.",),
    )
    written = WrittenText(
        markdown="The failure rate was 90% [1].",
        references={1: reference},
        quality_status="verified",
    )
    audit = SimpleNamespace(
        claims=[ExtractedClaim(ordinal=1, text="The failure rate was 90%.", citations=[1])],
        citation_checks=[
            CitationCheck(
                claim_ordinal=1,
                source_number=1,
                verdict="unsupported",
                confidence=0.2,
                rationale="numeric values differ",
            )
        ],
    )
    workflow = ResearchWorkflow.__new__(ResearchWorkflow)
    workflow._settings = SimpleNamespace(
        max_writer_grounding_retries=1,
        model_retry_backoff_seconds=0,
        stage_timeout_seconds=10,
    )
    workflow._repository = FakeRepository()

    result = await workflow._soft_grounding_repair(
        uuid4(),
        "Write a report",
        written,
        audit,
        _fallback_research_plan("Write a report"),
    )

    assert result.markdown == written.markdown
    assert any(
        event[0] == "citation_verification_degraded"
        for event in workflow._repository.events
    )
