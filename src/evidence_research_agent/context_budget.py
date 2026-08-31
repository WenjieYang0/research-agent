import json
from dataclasses import dataclass
from typing import Any, Literal

from .conversation_context import estimate_tokens


class ContextBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class ContextBudget:
    context_window_tokens: int
    output_reserve_tokens: int
    safety_margin_tokens: int

    @property
    def max_input_tokens(self) -> int:
        return max(
            1,
            self.context_window_tokens
            - self.output_reserve_tokens
            - self.safety_margin_tokens,
        )


@dataclass(frozen=True)
class PromptSection:
    name: str
    content: str
    priority: int
    required: bool = False
    preserve: Literal["head", "tail", "both"] = "head"


@dataclass(frozen=True)
class BudgetedPrompt:
    text: str
    estimated_tokens: int
    trimmed_sections: tuple[str, ...]
    omitted_sections: tuple[str, ...]


def estimate_agent_input(value: str | list[dict[str, Any]]) -> int:
    if isinstance(value, str):
        return estimate_tokens(value)
    return estimate_tokens(json.dumps(value, ensure_ascii=False, default=str))


def ensure_input_budget(
    value: str | list[dict[str, Any]],
    *,
    max_input_tokens: int,
    stage: str,
) -> int:
    estimated = estimate_agent_input(value)
    if estimated > max_input_tokens:
        raise ContextBudgetExceeded(
            f"{stage} input is approximately {estimated} tokens; "
            f"the configured request budget is {max_input_tokens}. "
            "Reduce the report or evidence context, or increase the stage context window."
        )
    return estimated


def assemble_prompt_sections(
    sections: list[PromptSection],
    *,
    max_input_tokens: int,
) -> BudgetedPrompt:
    required = [item for item in sections if item.required]
    optional = sorted(
        (item for item in sections if not item.required),
        key=lambda item: item.priority,
        reverse=True,
    )
    required_cost = sum(estimate_tokens(item.content) for item in required)
    if required_cost > max_input_tokens:
        names = ", ".join(item.name for item in required)
        raise ContextBudgetExceeded(
            f"Required prompt sections ({names}) need approximately {required_cost} tokens, "
            f"above the {max_input_tokens}-token input budget."
        )
    selected = list(required)
    used = required_cost
    trimmed: list[str] = []
    omitted: list[str] = []
    for item in optional:
        cost = estimate_tokens(item.content)
        remaining = max_input_tokens - used
        if cost <= remaining:
            selected.append(item)
            used += cost
            continue
        if remaining >= 200:
            content = truncate_to_tokens(item.content, remaining, preserve=item.preserve)
            if content:
                selected.append(
                    PromptSection(
                        name=item.name,
                        content=content,
                        priority=item.priority,
                        preserve=item.preserve,
                    )
                )
                used += estimate_tokens(content)
                trimmed.append(item.name)
                continue
        omitted.append(item.name)
    selected_by_name = {item.name: item for item in selected}
    ordered = [selected_by_name[item.name] for item in sections if item.name in selected_by_name]
    text = "\n\n".join(item.content for item in ordered if item.content.strip())
    return BudgetedPrompt(
        text=text,
        estimated_tokens=estimate_tokens(text),
        trimmed_sections=tuple(trimmed),
        omitted_sections=tuple(omitted),
    )


def truncate_to_tokens(
    text: str,
    token_budget: int,
    *,
    preserve: Literal["head", "tail", "both"] = "head",
) -> str:
    if token_budget <= 0 or not text:
        return ""
    current = estimate_tokens(text)
    if current <= token_budget:
        return text
    character_budget = max(1, int(len(text) * token_budget / max(1, current)))
    marker = "\n\n[context trimmed to request budget]\n\n"
    usable = max(1, character_budget - len(marker))
    if preserve == "tail":
        return marker.lstrip() + text[-usable:]
    if preserve == "both":
        head = usable // 2
        return text[:head].rstrip() + marker + text[-(usable - head) :].lstrip()
    return text[:usable].rstrip() + marker.rstrip()
