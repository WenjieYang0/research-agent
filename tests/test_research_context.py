from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

from evidence_research_agent.repository import EvidenceView
from evidence_research_agent.research_context import (
    build_evidence_coverage_matrix,
    infer_research_budget,
)
from evidence_research_agent.schemas import ResearchPlan


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        max_research_iterations=2,
        max_total_search_queries=8,
        max_sources_per_run=8,
    )


def test_research_budget_adapts_but_respects_hard_limits() -> None:
    short_plan = ResearchPlan(
        title="短报告",
        research_questions=["主要趋势是什么？"],
        queries=[
            {"query": "agent trends", "purpose": "find trends"},
            {"query": "智能体趋势", "purpose": "查找趋势"},
        ],
        writing={"length": "300字以内"},
    )
    deep_plan = ResearchPlan(
        title="系统综述",
        research_questions=[f"问题{i}" for i in range(1, 7)],
        queries=[
            {"query": "agent systems review", "purpose": "review systems"},
            {"query": "agent reliability papers", "purpose": "find papers"},
        ],
        writing={"length": "2000字", "deliverable": "系统综述"},
    )

    short = infer_research_budget("写300字以内的短报告", short_plan, _settings())
    deep = infer_research_budget("进行全面调研", deep_plan, _settings())

    assert short.max_iterations == 2
    assert deep.max_iterations == 2
    assert short.writing_chunk_limit < deep.writing_chunk_limit
    assert deep.max_total_queries <= 8


def test_explicit_short_report_is_not_promoted_to_deep_budget_by_outline_breadth() -> None:
    plan = ResearchPlan(
        title="浏览器 Agent",
        research_questions=[f"问题{i}" for i in range(1, 6)],
        queries=[
            {"query": "browser agent reliability", "purpose": "find reliability evidence"},
            {"query": "浏览器 Agent 技术路线", "purpose": "查找技术路线"},
        ],
        writing={"length": "700字", "structure": [f"章节{i}" for i in range(1, 6)]},
    )

    budget = infer_research_budget("写一篇约700字的中文分析", plan, _settings())

    assert budget.max_iterations == 2
    assert budget.writing_chunk_limit == 18


def test_deep_fresh_report_enables_bounded_section_writing() -> None:
    plan = ResearchPlan(
        title="Deep report",
        research_questions=[f"Question {index}" for index in range(6)],
        queries=[
            {"query": "latest agent systems", "purpose": "current systems"},
            {"query": "智能体最新进展", "purpose": "local sources"},
        ],
        writing={"length": "2500 words", "structure": [f"Section {i}" for i in range(6)]},
    )

    budget = infer_research_budget("latest comprehensive agent report", plan, _settings())

    assert budget.complexity == "deep"
    assert budget.section_writing is True
    assert budget.freshness_sensitive is True
    assert budget.max_total_queries <= _settings().max_total_search_queries


def test_incremental_research_uses_bounded_fast_budget() -> None:
    plan = ResearchPlan(
        title="补充调研",
        research_questions=["OAuth 2.1 有什么新要求？"],
        queries=[
            {"query": "OAuth 2.1 MCP", "purpose": "find updates"},
            {"query": "MCP authorization specification", "purpose": "find official docs"},
        ],
        writing={"length": "800字"},
    )

    budget = infer_research_budget(
        "继续搜索并更新报告",
        plan,
        _settings(),
        incremental=True,
    )

    assert budget.max_iterations == 1
    assert budget.max_total_queries == 3
    assert budget.writing_chunk_limit == 16


async def test_coverage_matrix_distinguishes_sufficient_and_weak_questions() -> None:
    query_one = "agent memory paper"
    query_two = "agent memory cost"
    plan = ResearchPlan(
        title="Agent memory",
        research_questions=["How is memory retrieved?", "What does memory cost?"],
        queries=[
            {
                "query": query_one,
                "purpose": "Find retrieval evidence",
                "question_numbers": [1],
            },
            {
                "query": query_two,
                "purpose": "Find cost evidence",
                "question_numbers": [2],
            },
        ],
    )
    evidence = [
        EvidenceView(
            evidence_id=uuid4(),
            source_id=uuid4(),
            title="Memory paper",
            url="https://arxiv.org/abs/2601.00001",
            fetched_at=datetime.now(UTC),
            content="The paper evaluates episodic memory retrieval for agents.",
            relevance_score=1.0,
            query=query_one,
        ),
        EvidenceView(
            evidence_id=uuid4(),
            source_id=uuid4(),
            title="Cost note",
            url="https://example.com/cost",
            fetched_at=datetime.now(UTC),
            content="A short note discusses memory storage cost.",
            relevance_score=1.0,
            query=query_two,
        ),
    ]

    matrix = await build_evidence_coverage_matrix(plan, evidence, min_sources=2)

    assert [item.status for item in matrix.questions] == ["sufficient", "weak"]
    assert matrix.coverage_ratio == 0.5
    assert not matrix.sufficient


async def test_mapped_query_does_not_make_irrelevant_evidence_sufficient() -> None:
    query = "agent authorization boundaries"
    plan = ResearchPlan(
        title="Agent authorization",
        research_questions=["Which authorization boundaries prevent unsafe agent actions?"],
        requirements=[
            {
                "description": "Identify authorization controls for unsafe actions",
                "question_numbers": [1],
            }
        ],
        queries=[
            {"query": query, "purpose": "Find controls", "question_numbers": [1]},
            {"query": "agent permissions", "purpose": "Find permissions", "question_numbers": [1]},
        ],
    )
    evidence = [
        EvidenceView(
            evidence_id=uuid4(),
            source_id=uuid4(),
            title="Image classifier paper",
            url="https://arxiv.org/abs/2601.00002",
            fetched_at=datetime.now(UTC),
            content="The paper compares convolutional image classifiers on three datasets.",
            relevance_score=1.0,
            query=query,
        )
    ]

    matrix = await build_evidence_coverage_matrix(plan, evidence, min_sources=1)

    assert matrix.questions[0].status == "missing"
    assert matrix.relevant_source_count == 0
    assert not matrix.sufficient


async def test_requirement_facets_prevent_partial_question_coverage() -> None:
    plan = ResearchPlan(
        title="Evidence Store",
        research_questions=["How is an Evidence Store designed and what are its limitations?"],
        requirements=[
            {"description": "Evidence Store architecture", "question_numbers": [1]},
            {"description": "Evidence Store limitations", "question_numbers": [1]},
        ],
        queries=[
            {
                "query": "evidence store architecture",
                "purpose": "Find design",
                "question_numbers": [1],
            },
            {
                "query": "evidence store limitations",
                "purpose": "Find limits",
                "question_numbers": [1],
            },
        ],
    )
    evidence = [
        EvidenceView(
            evidence_id=uuid4(),
            source_id=uuid4(),
            title="Evidence architecture",
            url="https://example.com/architecture",
            fetched_at=datetime.now(UTC),
            content="Evidence storage separates immutable snapshots from claims and reports.",
            relevance_score=1.0,
            query="evidence store architecture",
        ),
        EvidenceView(
            evidence_id=uuid4(),
            source_id=uuid4(),
            title="Provenance architecture",
            url="https://example.org/provenance",
            fetched_at=datetime.now(UTC),
            content="Versioned provenance connects report claims to immutable source snapshots.",
            relevance_score=1.0,
            query="evidence store architecture",
        ),
    ]

    matrix = await build_evidence_coverage_matrix(plan, evidence, min_sources=2)

    assert matrix.questions[0].requirement_count == 2
    assert matrix.questions[0].requirement_coverage_ratio < 1.0
    assert matrix.questions[0].status == "weak"
