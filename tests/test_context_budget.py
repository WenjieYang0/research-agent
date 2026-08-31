import pytest

from evidence_research_agent.context_budget import (
    ContextBudgetExceeded,
    PromptSection,
    assemble_prompt_sections,
    ensure_input_budget,
)


def test_optional_context_is_trimmed_without_touching_required_sections() -> None:
    result = assemble_prompt_sections(
        [
            PromptSection("request", "required request", priority=100, required=True),
            PromptSection("report", "long report text " * 2000, priority=80),
            PromptSection("history", "old history " * 2000, priority=20),
        ],
        max_input_tokens=600,
    )

    assert "required request" in result.text
    assert "report" in result.trimmed_sections
    assert "history" in result.omitted_sections
    assert result.estimated_tokens <= 600


def test_required_full_report_fails_instead_of_being_silently_truncated() -> None:
    with pytest.raises(ContextBudgetExceeded, match="Required prompt sections"):
        assemble_prompt_sections(
            [
                PromptSection(
                    "full_report",
                    "material report text " * 3000,
                    priority=100,
                    required=True,
                )
            ],
            max_input_tokens=300,
        )


def test_final_call_boundary_rejects_oversized_input() -> None:
    with pytest.raises(ContextBudgetExceeded, match="configured request budget"):
        ensure_input_budget("oversized " * 3000, max_input_tokens=100, stage="writer")
