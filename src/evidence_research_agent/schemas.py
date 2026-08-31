from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class SearchQuery(BaseModel):
    query: str = Field(min_length=3, max_length=300)
    purpose: str = Field(min_length=3, max_length=500)
    language: str = Field(default="unspecified", min_length=2, max_length=40)
    preferred_source_types: list[str] = Field(default_factory=list, max_length=5)
    question_numbers: list[int] = Field(default_factory=list, max_length=8)
    freshness: Literal["none", "month", "year"] = "none"


class WritingBrief(BaseModel):
    """Model-inferred output requirements; not a user-facing mode registry."""

    audience: str = Field(default="general informed reader", max_length=200)
    purpose: str = Field(default="explain and synthesize the research", max_length=300)
    deliverable: str = Field(default="coherent research report", max_length=120)
    output_language: str = Field(default="same as the user request", max_length=80)
    tone: str = Field(default="clear and analytical", max_length=120)
    length: str = Field(default="appropriate to the request", max_length=120)
    structure: list[str] = Field(default_factory=list, max_length=12)
    structure_is_explicit: bool = False
    use_bullets: bool = False
    citation_density: str = Field(default="selective", max_length=80)


class ResearchRequirement(BaseModel):
    description: str = Field(min_length=3, max_length=500)
    question_numbers: list[int] = Field(min_length=1, max_length=8)
    priority: Literal["required", "optional"] = "required"


class ResearchPlan(BaseModel):
    title: str = Field(min_length=3, max_length=300)
    queries: list[SearchQuery] = Field(min_length=2, max_length=6)
    research_questions: list[str] = Field(default_factory=list, max_length=8)
    requirements: list[ResearchRequirement] = Field(default_factory=list, max_length=12)
    writing: WritingBrief = Field(default_factory=WritingBrief)


class ResearchAssessment(BaseModel):
    sufficient: bool
    coverage_summary: str = Field(min_length=3, max_length=1200)
    gaps: list[str] = Field(default_factory=list, max_length=6)
    contradictions: list[str] = Field(default_factory=list, max_length=6)
    follow_up_queries: list[SearchQuery] = Field(default_factory=list, max_length=4)


class EvidenceCoverageQuestion(BaseModel):
    question_number: int = Field(ge=1)
    question: str = Field(min_length=3, max_length=500)
    status: Literal["sufficient", "weak", "missing"]
    independent_source_count: int = Field(ge=0)
    strong_source_count: int = Field(ge=0)
    source_titles: list[str] = Field(default_factory=list, max_length=5)
    mapped_queries: list[str] = Field(default_factory=list, max_length=8)
    top_relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    requirement_count: int = Field(default=1, ge=0)
    covered_requirement_count: int = Field(default=0, ge=0)
    requirement_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    covered_requirement_numbers: list[int] = Field(default_factory=list, max_length=12)


class EvidenceCoverageMatrix(BaseModel):
    questions: list[EvidenceCoverageQuestion] = Field(default_factory=list, max_length=8)
    total_source_count: int = Field(ge=0)
    relevant_source_count: int = Field(default=0, ge=0)
    covered_question_count: int = Field(ge=0)
    coverage_ratio: float = Field(ge=0.0, le=1.0)
    sufficient: bool
    contradictions: list[str] = Field(default_factory=list, max_length=6)


class EvidenceOutlineSection(BaseModel):
    heading: str = Field(min_length=2, max_length=160)
    purpose: str = Field(min_length=3, max_length=500)
    core_claim: str = Field(default="", max_length=700)
    section_role: str = Field(
        default="develop the assigned part of the argument", max_length=500
    )
    depends_on_sections: list[int] = Field(default_factory=list, max_length=6)
    handoff_to_next: str = Field(default="", max_length=500)
    avoid_repeating: list[str] = Field(default_factory=list, max_length=6)
    source_numbers: list[int] = Field(default_factory=list, max_length=12)
    question_numbers: list[int] = Field(default_factory=list, max_length=8)


class EvidenceSynthesis(BaseModel):
    central_thesis: str = Field(min_length=3, max_length=1500)
    argument_strategy: str = Field(
        default="Develop the evidence-led sections into one coherent answer.",
        max_length=1200,
    )
    writing_mode: Literal["parallel", "serial"] = "parallel"
    opening_commitments: list[str] = Field(default_factory=list, max_length=6)
    conclusion_commitments: list[str] = Field(default_factory=list, max_length=6)
    sections: list[EvidenceOutlineSection] = Field(min_length=1, max_length=12)
    material_caveats: list[str] = Field(default_factory=list, max_length=5)
    uncovered_question_numbers: list[int] = Field(default_factory=list, max_length=8)


class RouteDecision(BaseModel):
    mode: Literal["research", "answer", "rewrite"]
    reason: str = Field(min_length=3, max_length=500)
    standalone_request: str = Field(default="", max_length=6000)
    memory_summary: str = Field(default="", max_length=4000)
    active_topic: str = Field(default="", max_length=500)
    writing_preferences: list[str] = Field(default_factory=list, max_length=12)


class SessionMemoryState(BaseModel):
    summary: str = Field(default="", max_length=12000)
    active_topic: str = Field(default="", max_length=500)
    goals: list[str] = Field(default_factory=list, max_length=12)
    decisions: list[str] = Field(default_factory=list, max_length=20)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    writing_preferences: list[str] = Field(default_factory=list, max_length=12)
    open_questions: list[str] = Field(default_factory=list, max_length=12)


class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    score: float | None = None
    published_date: str | None = None


class FetchedDocument(BaseModel):
    url: str
    title: str
    content_type: str
    text: str
    content_hash: str
    extraction_metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractedClaim(BaseModel):
    ordinal: int
    text: str
    citations: list[int]


class CitationCheck(BaseModel):
    claim_ordinal: int
    source_number: int
    verdict: Literal["supported", "partially_supported", "unsupported"]
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str


class CitationCheckBatch(BaseModel):
    checks: list[CitationCheck]


class SourceAssessmentResult(BaseModel):
    source_number: int
    source_id: UUID
    title: str
    url: str
    category: str
    quality_score: float = Field(ge=0.0, le=1.0)
    is_primary: bool
    reasons: list[str]


class AuditMetrics(BaseModel):
    claim_count: int
    cited_claim_count: int
    citation_pair_count: int
    supported_citation_count: int
    supported_claim_count: int = 0
    cited_source_count: int
    citation_recall: float
    citation_support_rate: float
    citation_pair_support_rate: float = 0.0
    source_quality_average: float
    primary_source_ratio: float
    report_body_characters: int
    paragraph_count: int = 0
    bullet_line_ratio: float = 0.0
    citation_density_per_1000_chars: float = 0.0
    disclaimer_phrase_count: int = 0
    research_iterations: int = 1
    search_query_count: int = 0
    english_search_query_count: int = 0
    evidence_source_count: int = 0
    research_question_count: int = 0
    planned_question_coverage: float = 1.0
    report_question_coverage: float = 1.0


class ReportAudit(BaseModel):
    claims: list[ExtractedClaim]
    citation_checks: list[CitationCheck]
    sources: list[SourceAssessmentResult]
    metrics: AuditMetrics
    verification_status: Literal["completed", "incomplete"] = "completed"
    verification_method: Literal["llm", "heuristic"] = "llm"
    warnings: list[str] = Field(default_factory=list)


AuditSupportStatus = Literal[
    "directly_supported",
    "partially_supported",
    "jointly_supported",
    "inferred",
    "unsupported",
]


class AuditEvidenceResult(BaseModel):
    source_id: UUID
    chunk_id: UUID | None = None
    title: str
    url: str
    excerpt: str
    relation: str


class OnDemandClaimAudit(BaseModel):
    claim: str
    report_section: str = ""
    support_status: AuditSupportStatus
    explanation: str
    evidence: list[AuditEvidenceResult] = Field(default_factory=list, max_length=8)


class OnDemandAuditResult(BaseModel):
    conversation_id: UUID
    report_version: int
    question: str
    matched_report_spans: list[str] = Field(default_factory=list, max_length=3)
    claims: list[OnDemandClaimAudit] = Field(default_factory=list, max_length=5)
    research_required: bool = False
    warnings: list[str] = Field(default_factory=list, max_length=5)


class AuditJudgment(BaseModel):
    claim_ordinal: int = Field(ge=1, le=5)
    support_status: AuditSupportStatus
    explanation: str = Field(min_length=3, max_length=800)


class AuditJudgmentBatch(BaseModel):
    judgments: list[AuditJudgment] = Field(max_length=5)


class RetryCounts(BaseModel):
    network: int = 0
    structured_output: int = 0
    writer_citation: int = 0
    writer_grounding: int = 0


class UsageCounts(BaseModel):
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class QueuedRun(BaseModel):
    conversation_id: UUID
    run_id: UUID
    status: str
    phase: str
    requested_mode: str | None = None
    resolved_mode: str | None = None


class RunStatus(BaseModel):
    conversation_id: UUID
    run_id: UUID
    kind: str
    query: str
    status: str
    phase: str
    requested_mode: str | None
    resolved_mode: str | None
    contextual_query: str | None = None
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    attempt_count: int
    max_attempts: int
    cancel_requested: bool
    error: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    report_version: int | None = None
    report_path: str | None = None
    audit_path: str | None = None
    response_text: str | None = None
    quality_status: str | None = None
    quality_warning: str | None = None
    retry_counts: RetryCounts = Field(default_factory=RetryCounts)
    usage: UsageCounts = Field(default_factory=UsageCounts)


class RunEventResult(BaseModel):
    id: int
    kind: str
    message: str
    data: dict[str, Any]
    created_at: datetime


class ConversationMessageResult(BaseModel):
    id: UUID
    run_id: UUID | None
    role: Literal["user", "assistant"]
    content: str
    details: dict[str, Any]
    created_at: datetime


class ConversationSummary(BaseModel):
    conversation_id: UUID
    title: str
    updated_at: datetime
    last_message: str | None
    message_count: int
    memory_summary: str = ""


class ConversationContextResult(BaseModel):
    conversation_id: UUID
    memory_summary: str
    active_topic: str = ""
    writing_preferences: list[str] = Field(default_factory=list)
    memory_version: int = 0
    estimated_history_tokens: int = 0
    compaction_trigger_tokens: int = 0
    context_usage_ratio: float = 0.0


class ResearchResult(BaseModel):
    conversation_id: UUID
    run_id: UUID
    report_version: int
    report_path: str
    audit_path: str | None = None
    metrics: AuditMetrics | None = None
    retry_counts: RetryCounts
    usage: UsageCounts
    quality_status: str = "verified"
    quality_warning: str | None = None
