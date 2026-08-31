import json
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from .schemas import ConversationSummary, RunEventResult, RunStatus

TERMINAL_STATUSES = {
    "completed",
    "needs_revision",
    "insufficient_evidence",
    "failed",
    "cancelled",
}

_TIMELINE_KINDS = {
    "queued",
    "claimed",
    "routing",
    "route_selected",
    "planning",
    "searching",
    "fetching",
    "coverage_assessing",
    "coverage_assessed",
    "adaptive_researching",
    "adaptive_research_completed",
    "context_assembled",
    "writing",
    "rewriting",
    "editing",
    "answering",
    "section_writing",
    "global_editing",
    "verifying",
    "risk_citation_screened",
    "grounding_repair",
    "grounding_repaired",
    "completed",
    "needs_revision",
    "insufficient_evidence",
    "cancelled",
    "failed",
}


def is_timeline_event(event: RunEventResult) -> bool:
    return event.kind in _TIMELINE_KINDS or event.kind.endswith(
        ("_degraded", "_failed", "_rejected", "_retry")
    )


def build_inspection_payload(
    status: RunStatus,
    events: list[RunEventResult],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    started_at = status.started_at or status.created_at
    ended_at = status.completed_at or now
    duration_seconds = max(0.0, (ended_at - started_at).total_seconds())
    trace_id = f"trace_{status.run_id.hex}"

    stage_usage: defaultdict[str, dict[str, int]] = defaultdict(
        lambda: {"requests": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    )
    for event in events:
        if event.kind != "model_usage":
            continue
        stage = str(event.data.get("stage", "unknown"))
        for key in ("requests", "input_tokens", "output_tokens", "total_tokens"):
            stage_usage[stage][key] += int(event.data.get(key, 0))

    timeline = [
        {
            "elapsed_seconds": max(0.0, (event.created_at - started_at).total_seconds()),
            "created_at": event.created_at.isoformat(),
            "kind": event.kind,
            "message": event.message,
        }
        for event in events
        if is_timeline_event(event)
    ]

    latest_by_kind = {event.kind: event for event in events}
    decisions: list[dict[str, Any]] = []
    route = latest_by_kind.get("route_selected")
    if route is not None:
        decisions.append(
            {
                "type": "route",
                "mode": route.data.get("mode"),
                "reason": route.data.get("reason"),
            }
        )
    budget = latest_by_kind.get("research_budget")
    if budget is not None:
        decisions.append({"type": "research_budget", **budget.data})
    coverage_events = [event for event in events if event.kind == "coverage_assessed"]
    for index, event in enumerate(coverage_events, start=1):
        decisions.append(
            {
                "type": "coverage",
                "iteration": index,
                "source_count": event.data.get("source_count"),
                "minimum_sources": event.data.get("minimum_sources"),
                "coverage_ratio": event.data.get("coverage_ratio"),
            }
        )
    adaptive = latest_by_kind.get("adaptive_research_completed")
    if adaptive is not None:
        decisions.append(
            {
                "type": "adaptive_research",
                "queries": adaptive.data.get("queries", []),
            }
        )
    context = latest_by_kind.get("context_assembled")
    if context is not None:
        decisions.append({"type": "writing_context", **context.data})

    return {
        "run": {
            "run_id": str(status.run_id),
            "conversation_id": str(status.conversation_id),
            "trace_id": trace_id,
            "trace_dashboard": "https://platform.openai.com/traces",
            "kind": status.kind,
            "query": status.query,
            "status": status.status,
            "phase": status.phase,
            "requested_mode": status.requested_mode,
            "resolved_mode": status.resolved_mode,
            "attempt_count": status.attempt_count,
            "max_attempts": status.max_attempts,
            "duration_seconds": duration_seconds,
            "error": status.error,
        },
        "timeline": timeline,
        "decisions": decisions,
        "stage_usage": dict(stage_usage),
        "usage": status.usage.model_dump(mode="json"),
        "retries": status.retry_counts.model_dump(mode="json"),
        "raw_status": status.model_dump(mode="json"),
        "events": [event.model_dump(mode="json") for event in events],
    }


def build_session_inspection_payload(
    conversation: ConversationSummary,
    runs: list[tuple[RunStatus, list[RunEventResult]]],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build one inspectable chain spanning every run in a conversation."""
    now = now or datetime.now(UTC)
    run_payloads = [
        build_inspection_payload(status, events, now=now) for status, events in runs
    ]
    usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    retries = {"network": 0, "structured_output": 0, "writer_citation": 0, "writer_grounding": 0}
    total_duration = 0.0
    for payload in run_payloads:
        total_duration += float(payload["run"]["duration_seconds"])
        for key in usage:
            usage[key] += int(payload["usage"][key])
        for key in retries:
            retries[key] += int(payload["retries"][key])

    return {
        "session": {
            "conversation_id": str(conversation.conversation_id),
            "title": conversation.title,
            "updated_at": conversation.updated_at.isoformat(),
            "message_count": conversation.message_count,
            "last_message": conversation.last_message,
            "memory_summary": conversation.memory_summary,
            "run_count": len(run_payloads),
            "total_duration_seconds": total_duration,
        },
        "runs": run_payloads,
        "usage": usage,
        "retries": retries,
    }


def render_session_choices(conversations: list[ConversationSummary]) -> str:
    lines = ["最近会话（按最后对话时间排序）"]
    for index, conversation in enumerate(conversations, start=1):
        updated_at = conversation.updated_at.astimezone().strftime("%m-%d %H:%M")
        title = _compact(conversation.title or "未命名会话", 58)
        last_message = _compact(conversation.last_message or "尚无消息", 72)
        lines.append(
            f"  [{index}] {updated_at}  {title}  ({conversation.message_count} 条消息)"
        )
        lines.append(f"      {last_message}")
    return "\n".join(lines)


def render_session_inspection(payload: dict[str, Any]) -> str:
    session = payload["session"]
    lines = [
        f"Session: {session['title']}",
        f"更新于: {_format_timestamp(str(session['updated_at']))}  "
        f"消息: {session['message_count']}  执行: {session['run_count']}",
    ]
    if session.get("memory_summary"):
        lines.append(f"会话记忆: {_compact(str(session['memory_summary']), 180)}")

    lines.append("\nSession 链路")
    runs = payload["runs"]
    if not runs:
        lines.append("  (该会话还没有执行记录)")
    for index, run_payload in enumerate(runs, start=1):
        run = run_payload["run"]
        usage = run_payload["usage"]
        route = f"{run['requested_mode'] or '-'} → {run['resolved_mode'] or '-'}"
        lines.extend(
            (
                f"\n  [{index}] {run['kind']}  {str(run['status']).upper()} / {run['phase']}",
                f"      问题: {_compact(str(run['query']), 120)}",
                f"      路由: {route}  耗时: {_format_duration(float(run['duration_seconds']))}  "
                f"Token: {int(usage['total_tokens']):,}",
                f"      流程: {_render_flow(run_payload['timeline'])}",
            )
        )
        for decision in run_payload["decisions"]:
            lines.append(f"      决策: {_render_decision(decision)}")
        lines.append(f"      Trace: {run['trace_id']}")
        if run.get("error"):
            lines.append(f"      失败: {_compact(str(run['error']), 300)}")

    usage = payload["usage"]
    retries = payload["retries"]
    lines.extend(
        (
            "\nSession 汇总",
            f"  累计执行耗时: {_format_duration(float(session['total_duration_seconds']))}  "
            f"模型请求: {int(usage['requests'])}  Token: {int(usage['total_tokens']):,}",
            "  重试: "
            f"network={retries['network']}, structured={retries['structured_output']}, "
            f"citation={retries['writer_citation']}, grounding={retries['writer_grounding']}",
        )
    )
    return "\n".join(lines)


def render_inspection(payload: dict[str, Any]) -> str:
    run = payload["run"]
    lines = [
        f"Run {run['run_id']}  {str(run['status']).upper()} / {run['phase']}",
        f"Conversation: {run['conversation_id']}",
        f"Duration: {_format_duration(float(run['duration_seconds']))}",
        f"Route: {run['requested_mode'] or '-'} -> {run['resolved_mode'] or '-'}",
        f"Trace: {run['trace_id']}",
        f"Question: {_compact(str(run['query']), 140)}",
    ]

    lines.append("\nTimeline")
    timeline = payload["timeline"]
    if timeline:
        for item in timeline:
            lines.append(
                f"  +{_format_duration(float(item['elapsed_seconds']))}  "
                f"{item['kind']:<29} {_compact(str(item['message']), 100)}"
            )
    else:
        lines.append("  (no milestone events)")

    decisions = payload["decisions"]
    if decisions:
        lines.append("\nKey decisions")
        for item in decisions:
            lines.append(f"  {_render_decision(item)}")

    lines.append("\nModel usage")
    stage_usage = payload["stage_usage"]
    if stage_usage:
        for stage, usage in stage_usage.items():
            lines.append(
                f"  {stage:<29} {int(usage['requests']):>2} req  "
                f"{int(usage['total_tokens']):>10,} tokens"
            )
    total = payload["usage"]
    lines.append(
        f"  {'Total recorded':<29} {int(total['requests']):>2} req  "
        f"{int(total['total_tokens']):>10,} tokens"
    )
    retries = payload["retries"]
    lines.append(
        "Retries: "
        f"network={retries['network']}, structured={retries['structured_output']}, "
        f"citation={retries['writer_citation']}, grounding={retries['writer_grounding']}"
    )
    if run.get("error"):
        lines.extend(("\nFailure", f"  {_compact(str(run['error']), 500)}"))
    return "\n".join(lines)


def render_live_event(event: RunEventResult, started_at: datetime) -> str:
    elapsed = max(0.0, (event.created_at - started_at).total_seconds())
    return f"+{_format_duration(elapsed)}  {event.kind:<29} {_compact(event.message, 100)}"


def inspection_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _render_flow(timeline: list[dict[str, Any]]) -> str:
    milestones: list[tuple[str, float]] = []
    for item in timeline:
        kind = str(item["kind"])
        if milestones and milestones[-1][0] == kind:
            continue
        milestones.append((kind, float(item["elapsed_seconds"])))
    if not milestones:
        return "尚无阶段事件"
    if len(milestones) > 14:
        milestones = milestones[:7] + [("…", -1)] + milestones[-6:]
    return " → ".join(
        kind if elapsed < 0 else f"{kind}(+{_format_duration(elapsed)})"
        for kind, elapsed in milestones
    )


def _format_timestamp(value: str) -> str:
    return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M:%S")


def _render_decision(item: dict[str, Any]) -> str:
    kind = item["type"]
    if kind == "route":
        return f"Route: {item.get('mode')} — {_compact(str(item.get('reason') or ''), 160)}"
    if kind == "research_budget":
        return (
            "Budget: "
            f"iterations={item.get('max_iterations')}, queries={item.get('max_total_queries')}, "
            f"min_sources={item.get('min_sources')}, "
            f"writing_chunks={item.get('writing_chunk_limit')}"
        )
    if kind == "coverage":
        ratio = float(item.get("coverage_ratio") or 0.0)
        return (
            f"Coverage {item.get('iteration')}: sources={item.get('source_count')}/"
            f"{item.get('minimum_sources')}, questions={ratio:.0%}"
        )
    if kind == "adaptive_research":
        queries = item.get("queries") or []
        return f"Adaptive research: {len(queries)} searches — {_compact('; '.join(queries), 180)}"
    if kind == "writing_context":
        return (
            "Writing context: "
            f"{item.get('writing_chunks')} chunks from {item.get('writing_sources')} sources"
        )
    return json.dumps(item, ensure_ascii=False)


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:d}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def _compact(text: str, limit: int) -> str:
    normalized = " ".join(text.split())
    return normalized if len(normalized) <= limit else normalized[: limit - 1].rstrip() + "…"
