import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agents import Agent, RunConfig, Runner
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from .context_budget import ensure_input_budget

ValidationFunction = Callable[[object], Any]
RetryObserver = Callable[[str, str, int, Exception], Awaitable[None]]
RunnerFunction = Callable[..., Awaitable[Any]]


@dataclass(frozen=True)
class ValidatedOutput[T]:
    value: T
    network_retries: int
    structured_output_retries: int
    requests: int
    input_tokens: int
    output_tokens: int
    total_tokens: int


class StructuredOutputRepairExhausted(RuntimeError):
    pass


def is_transient_model_error(error: Exception) -> bool:
    if isinstance(error, TimeoutError):
        return True
    if isinstance(
        error, (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
    ):
        return True
    status_code = getattr(error, "status_code", None)
    return status_code in {408, 409, 429, 500, 502, 503, 504}


async def run_validated_output[T](
    agent: Agent[None],
    initial_input: str | list[dict[str, Any]],
    validator: Callable[[object], T],
    *,
    stage: str,
    max_structured_output_retries: int,
    max_network_retries: int,
    retry_backoff_seconds: float,
    request_timeout_seconds: float | None = None,
    trace_include_sensitive_data: bool = False,
    on_retry: RetryObserver | None = None,
    runner: RunnerFunction = Runner.run,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    max_input_tokens: int | None = None,
) -> ValidatedOutput[T]:
    """Run an agent and repair invalid JSON separately from transient request retries."""
    current_input: str | list[dict[str, Any]] = initial_input
    network_retries = 0
    structured_retries = 0
    requests = 0
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0

    while True:
        request_retry = 0
        while True:
            try:
                if max_input_tokens is not None:
                    ensure_input_budget(
                        current_input,
                        max_input_tokens=max_input_tokens,
                        stage=stage,
                    )
                if request_timeout_seconds is None:
                    result = await runner(
                        agent,
                        current_input,
                        max_turns=2,
                        run_config=RunConfig(
                            trace_include_sensitive_data=trace_include_sensitive_data
                        ),
                    )
                else:
                    async with asyncio.timeout(request_timeout_seconds):
                        result = await runner(
                            agent,
                            current_input,
                            max_turns=2,
                            run_config=RunConfig(
                                trace_include_sensitive_data=trace_include_sensitive_data
                            ),
                        )
                usage = getattr(getattr(result, "context_wrapper", None), "usage", None)
                requests += getattr(usage, "requests", 0)
                input_tokens += getattr(usage, "input_tokens", 0)
                output_tokens += getattr(usage, "output_tokens", 0)
                total_tokens += getattr(usage, "total_tokens", 0)
                break
            except Exception as exc:
                if not is_transient_model_error(exc) or request_retry >= max_network_retries:
                    raise
                request_retry += 1
                network_retries += 1
                if on_retry is not None:
                    await on_retry("network", stage, network_retries, exc)
                await sleep(retry_backoff_seconds * (2 ** (request_retry - 1)))

        try:
            value = validator(result.final_output)
        except (TypeError, ValueError) as exc:
            if structured_retries >= max_structured_output_retries:
                raise StructuredOutputRepairExhausted(
                    f"{stage} structured output remained invalid after "
                    f"{structured_retries} repair attempts: {exc}"
                ) from exc
            structured_retries += 1
            if on_retry is not None:
                await on_retry("structured_output", stage, structured_retries, exc)
            current_input = result.to_input_list()
            current_input.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response failed application validation. Correct every "
                        "listed JSON schema or completeness error and return the full corrected "
                        "JSON object only. Do not include Markdown fences or commentary.\n\n"
                        f"Validation error:\n{_compact_error(exc)}\n\n"
                        f"Previous output:\n{str(result.final_output)[:12000]}"
                    ),
                }
            )
            continue

        return ValidatedOutput(
            value=value,
            network_retries=network_retries,
            structured_output_retries=structured_retries,
            requests=requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
        )


def _compact_error(error: Exception) -> str:
    text = str(error).strip() or type(error).__name__
    return text[:4000]
