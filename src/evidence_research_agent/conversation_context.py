import json
import math
import re
import uuid
from dataclasses import dataclass

from .evidence import render_untrusted_source_data
from .repository import EvidenceView, ResearchRepository
from .retrieval import HybridRetriever


@dataclass(frozen=True)
class ConversationContext:
    memory_summary: str
    active_topic: str
    writing_preferences: tuple[str, ...]
    recent_messages: tuple[tuple[str, str], ...]
    current_report: str
    evidence: tuple[EvidenceView, ...]
    relevant_history: tuple[tuple[str, str], ...] = ()
    memory_version: int = 0
    estimated_tokens: int = 0
    context_ratio: float = 0.0

    def render(
        self,
        *,
        include_report: bool,
        include_evidence: bool,
        include_messages: bool = True,
    ) -> str:
        recent = "\n".join(
            f"{role.upper()}: {content}" for role, content in self.recent_messages
        )
        parts = [
            f"Session summary:\n{self.memory_summary or '(empty)'}",
            f"Active topic:\n{self.active_topic or '(unspecified)'}",
            "Writing preferences:\n"
            + json.dumps(self.writing_preferences, ensure_ascii=False),
        ]
        if include_messages:
            parts.append(f"Recent conversation:\n{recent or '(none)'}")
            recalled = "\n".join(
                f"{role.upper()}: {content}" for role, content in self.relevant_history
            )
            parts.append(f"Relevant older conversation:\n{recalled or '(none)'}")
        if include_report:
            parts.append(f"Current report:\n{self.current_report or '(none)'}")
        if include_evidence:
            snippets = []
            for index, item in enumerate(self.evidence, start=1):
                snippets.append(
                    f"EVIDENCE {index}\nTitle: {item.title}\nURL: {item.url}\n"
                    f"Excerpt:\n{render_untrusted_source_data(item.content)}"
                )
            parts.append("Relevant saved evidence:\n" + "\n\n".join(snippets))
        return "\n\n".join(parts)


async def load_conversation_context(
    repository: ResearchRepository,
    conversation_id: uuid.UUID,
    *,
    current_run_id: uuid.UUID | None,
    evidence: list[EvidenceView] | None = None,
    message_limit: int = 8,
    query: str = "",
    retriever: HybridRetriever | None = None,
    recent_token_budget: int | None = None,
    retrieved_history_items: int = 0,
    context_window_tokens: int = 64_000,
) -> ConversationContext:
    memory_summary, memory = await repository.get_conversation_memory(conversation_id)
    snapshot = (
        await repository.get_latest_memory_snapshot(conversation_id)
        if hasattr(repository, "get_latest_memory_snapshot")
        else None
    )
    if snapshot is not None:
        memory_summary = snapshot.summary
        memory = {**snapshot.state, **memory}
    messages = (
        await repository.list_conversation_messages(conversation_id)
        if hasattr(repository, "list_conversation_messages")
        else await repository.list_recent_messages(conversation_id, limit=message_limit)
    )
    latest_report = await repository.get_latest_report(conversation_id)
    eligible = [
        item
        for item in messages
        if item.run_id != current_run_id
        and not (
            item.role == "assistant" and item.details.get("mode") in {"research", "rewrite"}
        )
    ]
    if recent_token_budget is None:
        recent = eligible[-message_limit:]
    else:
        recent = _take_recent_by_tokens(eligible, recent_token_budget)
    recent_ids = {item.id for item in recent}
    older = [item for item in eligible if item.id not in recent_ids]
    relevant = []
    if query and retriever is not None and older and retrieved_history_items > 0:
        ranked = await retriever.rank(
            query,
            [item.content[:4000] for item in older],
            min(retrieved_history_items, len(older)),
        )
        relevant = [older[item.ordinal] for item in ranked.items]
    report = latest_report.markdown if latest_report is not None else ""
    estimated_tokens = estimate_tokens(
        "\n".join(
            [
                memory_summary,
                *(item.content for item in recent),
                *(item.content for item in relevant),
                report,
                *(item.content for item in evidence or []),
            ]
        )
    )
    return ConversationContext(
        memory_summary=memory_summary,
        active_topic=str(memory.get("active_topic", "")),
        writing_preferences=tuple(memory.get("writing_preferences", [])),
        recent_messages=tuple((item.role, item.content) for item in recent),
        current_report=report,
        evidence=tuple(evidence or []),
        relevant_history=tuple((item.role, item.content[:2000]) for item in relevant),
        memory_version=snapshot.version if snapshot is not None else 0,
        estimated_tokens=estimated_tokens,
        context_ratio=min(1.0, estimated_tokens / max(1, context_window_tokens)),
    )


def estimate_tokens(text: str) -> int:
    """Provider-independent estimate suitable for compaction thresholds, not billing."""
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    remainder = max(0, len(text) - cjk)
    return max(1, math.ceil(cjk / 1.5 + remainder / 4.0)) if text else 0


def _take_recent_by_tokens(messages: list, budget: int) -> list:
    selected = []
    used = 0
    for item in reversed(messages):
        cost = estimate_tokens(item.content)
        if selected and used + cost > budget:
            break
        selected.append(item)
        used += cost
    return list(reversed(selected))
