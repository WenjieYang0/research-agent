from dataclasses import dataclass

import pytest
from agents import Agent

from evidence_research_agent.llm import parse_research_plan
from evidence_research_agent.structured_output import (
    StructuredOutputRepairExhausted,
    run_validated_output,
)


@dataclass
class FakeResult:
    final_output: str

    def to_input_list(self) -> list[dict]:
        return [{"role": "assistant", "content": self.final_output}]


async def no_sleep(_: float) -> None:
    return None


async def test_invalid_json_is_repaired_with_validation_feedback() -> None:
    outputs = [
        FakeResult('{"title":"Too short","queries":[]}'),
        FakeResult(
            '{"title":"Valid plan","queries":['
            '{"query":"official agent docs","purpose":"Find primary sources"},'
            '{"query":"agent research papers","purpose":"Find published evidence"}]}'
        ),
    ]
    inputs = []
    events = []

    async def runner(_agent, current_input, **_kwargs):
        inputs.append(current_input)
        return outputs.pop(0)

    async def observer(retry_type, stage, attempt, error):
        events.append((retry_type, stage, attempt, str(error)))

    result = await run_validated_output(
        Agent(name="test"),
        "make a plan",
        parse_research_plan,
        stage="planner",
        max_structured_output_retries=2,
        max_network_retries=1,
        retry_backoff_seconds=0,
        on_retry=observer,
        runner=runner,
        sleep=no_sleep,
    )

    assert result.value.title == "Valid plan"
    assert result.structured_output_retries == 1
    assert result.network_retries == 0
    assert events[0][0:3] == ("structured_output", "planner", 1)
    assert "Validation error" in inputs[1][-1]["content"]
    assert "too_short" in inputs[1][-1]["content"]


async def test_network_retry_is_counted_without_starting_format_repair() -> None:
    class TemporaryServiceError(RuntimeError):
        status_code = 503

    calls = 0
    events = []

    async def runner(_agent, _current_input, **_kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise TemporaryServiceError("temporary outage")
        return FakeResult(
            '{"title":"Valid plan","queries":['
            '{"query":"query one","purpose":"purpose one"},'
            '{"query":"query two","purpose":"purpose two"}]}'
        )

    async def observer(retry_type, stage, attempt, error):
        events.append((retry_type, stage, attempt, str(error)))

    result = await run_validated_output(
        Agent(name="test"),
        "make a plan",
        parse_research_plan,
        stage="planner",
        max_structured_output_retries=2,
        max_network_retries=1,
        retry_backoff_seconds=0,
        on_retry=observer,
        runner=runner,
        sleep=no_sleep,
    )

    assert result.network_retries == 1
    assert result.structured_output_retries == 0
    assert events[0][0] == "network"


async def test_sensitive_trace_setting_is_forwarded_to_runner() -> None:
    run_configs = []

    async def runner(_agent, _current_input, **kwargs):
        run_configs.append(kwargs["run_config"])
        return FakeResult(
            '{"title":"Valid plan","queries":['
            '{"query":"query one","purpose":"purpose one"},'
            '{"query":"query two","purpose":"purpose two"}]}'
        )

    await run_validated_output(
        Agent(name="test"),
        "make a plan",
        parse_research_plan,
        stage="planner",
        max_structured_output_retries=0,
        max_network_retries=0,
        retry_backoff_seconds=0,
        trace_include_sensitive_data=True,
        runner=runner,
        sleep=no_sleep,
    )

    assert run_configs[0].trace_include_sensitive_data is True


async def test_invalid_output_stops_after_repair_budget() -> None:
    async def runner(_agent, _current_input, **_kwargs):
        return FakeResult("not json")

    with pytest.raises(StructuredOutputRepairExhausted, match="after 1 repair attempts"):
        await run_validated_output(
            Agent(name="test"),
            "make a plan",
            parse_research_plan,
            stage="planner",
            max_structured_output_retries=1,
            max_network_retries=0,
            retry_backoff_seconds=0,
            runner=runner,
            sleep=no_sleep,
        )
