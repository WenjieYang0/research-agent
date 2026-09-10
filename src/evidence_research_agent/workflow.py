import asyncio
import inspect
import json
import re
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

from agents import RunConfig, Runner, custom_span, flush_traces, function_tool, trace
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .citation_verification import (
    ReferenceContext,
    extract_claims,
    report_body_character_count,
    writing_quality_metrics,
)
from .config import Settings
from .context_budget import (
    ContextBudget,
    PromptSection,
    assemble_prompt_sections,
    ensure_input_budget,
)
from .conversation_context import estimate_tokens, load_conversation_context
from .evidence import (
    chunk_document,
    rank_chunks,
    render_chunk_for_retrieval,
    render_untrusted_source_data,
    safe_tool_excerpt,
)
from .fetch import DocumentFetcher, canonicalize_url, document_from_extracted_text
from .llm import (
    configure_sdk_tracing,
    create_adaptive_research_agent,
    create_answer_agent,
    create_citation_verifier_agent,
    create_global_editor_agent,
    create_memory_compactor_agent,
    create_message_router_agent,
    create_planner_agent,
    create_report_editor_agent,
    create_synthesis_agent,
    create_writer_agent,
    parse_evidence_synthesis,
    parse_research_plan,
    parse_route_decision,
    parse_session_memory,
    render_route_input,
    validate_citation_checks,
)
from .repository import EvidenceView, ResearchRepository
from .research_analysis import detect_contradiction_candidates
from .research_context import (
    ResearchBudget,
    assemble_research_evidence,
    build_evidence_coverage_matrix,
    infer_research_budget,
)
from .retrieval import HybridRetriever
from .schemas import (
    AuditMetrics,
    CitationCheck,
    EvidenceCoverageMatrix,
    EvidenceOutlineSection,
    EvidenceSynthesis,
    ExtractedClaim,
    FetchedDocument,
    QueuedRun,
    ReportAudit,
    ResearchAssessment,
    ResearchPlan,
    ResearchRequirement,
    ResearchResult,
    RouteDecision,
    SearchQuery,
    SearchResult,
    SourceAssessmentResult,
)
from .search import SearchProvider, TavilyContentExtractor, TavilySearchProvider
from .source_quality import assess_source_quality
from .structured_output import (
    StructuredOutputRepairExhausted,
    is_transient_model_error,
    run_validated_output,
)


class RunCancelled(RuntimeError):
    pass


class RunLeaseLost(RuntimeError):
    pass


DURABLE_BOUNDARY_AFTER_PLANNING = "after_planning"
DURABLE_BOUNDARY_AFTER_EVIDENCE = "after_evidence_persisted"
DURABLE_BOUNDARY_BEFORE_WRITING = "before_writing"
StageBoundaryHook = Callable[[str, uuid.UUID], Awaitable[None]]


@dataclass(frozen=True)
class WrittenText:
    markdown: str
    references: dict[int, ReferenceContext]
    quality_status: str
    quality_warning: str | None = None
    research_question_count: int = 0
    planned_question_coverage: float = 1.0
    research_questions: tuple[str, ...] = ()
    incremental_update: bool = False


@contextmanager
def _trace_run(
    run_id: uuid.UUID,
    conversation_id: uuid.UUID,
    run_kind: str,
    requested_mode: str | None,
) -> Iterator[None]:
    try:
        with trace(
            "Evidence Research Run",
            trace_id=f"trace_{run_id.hex}",
            group_id=str(conversation_id),
            metadata={
                "run_id": str(run_id),
                "conversation_id": str(conversation_id),
                "run_kind": run_kind,
                "requested_mode": requested_mode or "",
            },
        ):
            yield
    finally:
        flush_traces()


class ResearchWorkflow:
    def __init__(
        self,
        settings: Settings,
        factory: async_sessionmaker[AsyncSession],
        *,
        search_provider: SearchProvider | None = None,
        fetcher: DocumentFetcher | None = None,
        content_extractor: object | None = None,
        stage_boundary_hook: StageBoundaryHook | None = None,
    ) -> None:
        self._settings = settings
        configure_sdk_tracing(settings)
        self._repository = ResearchRepository(factory)
        self._retriever = HybridRetriever(
            embedding_model=settings.embedding_model,
            reranker_model=settings.reranker_model,
            timeout_seconds=settings.retrieval_timeout_seconds,
            rerank_candidates=settings.rerank_candidates,
            enabled=settings.hybrid_retrieval_enabled,
            model_cache_dir=str(settings.embedding_cache_dir),
            embedding_store=self._repository,
        )
        self._search = search_provider
        self._fetcher = fetcher or DocumentFetcher(
            timeout_seconds=settings.fetch_timeout_seconds,
            max_document_bytes=settings.max_document_bytes,
        )
        configured_tavily_key = getattr(settings, "tavily_api_key", None)
        tavily_key = (
            configured_tavily_key.get_secret_value()
            if configured_tavily_key is not None
            and hasattr(configured_tavily_key, "get_secret_value")
            else str(configured_tavily_key or "")
        )
        self._content_extractor = content_extractor or (
            TavilyContentExtractor(tavily_key) if tavily_key else None
        )
        self._stage_boundary_hook = stage_boundary_hook

    async def _stage_boundary(self, stage: str, run_id: uuid.UUID) -> None:
        """Notify an optional observer after work reaches a durable boundary."""
        if self._stage_boundary_hook is not None:
            await self._stage_boundary_hook(stage, run_id)

    async def enqueue_research(
        self, query: str, conversation_id: uuid.UUID | None = None
    ) -> QueuedRun:
        return await self._repository.enqueue_run(
            query,
            conversation_id,
            kind="research",
            max_attempts=self._settings.run_max_attempts,
        )

    async def enqueue_rewrite(self, conversation_id: uuid.UUID, instruction: str) -> QueuedRun:
        return await self._repository.enqueue_run(
            instruction,
            conversation_id,
            kind="rewrite",
            max_attempts=self._settings.run_max_attempts,
        )

    async def enqueue_message(
        self,
        content: str,
        conversation_id: uuid.UUID | None = None,
        *,
        mode: str = "auto",
    ) -> QueuedRun:
        if mode not in {"auto", "research", "answer", "rewrite"}:
            raise ValueError(f"Unsupported message mode: {mode}")
        return await self._repository.enqueue_message(
            content,
            conversation_id,
            mode=mode,
            max_attempts=self._settings.run_max_attempts,
        )

    async def run(self, query: str, conversation_id: uuid.UUID | None = None) -> ResearchResult:
        queued = await self.enqueue_research(query, conversation_id)
        try:
            return await self.execute_run(queued.run_id)
        except RunCancelled:
            await self._repository.cancel(queued.run_id)
            raise
        except Exception as exc:
            await self._repository.fail(queued.run_id, f"{type(exc).__name__}: {exc}")
            raise

    async def rewrite(self, conversation_id: uuid.UUID, instruction: str) -> ResearchResult:
        queued = await self.enqueue_rewrite(conversation_id, instruction)
        try:
            return await self.execute_run(queued.run_id)
        except RunCancelled:
            await self._repository.cancel(queued.run_id)
            raise
        except Exception as exc:
            await self._repository.fail(queued.run_id, f"{type(exc).__name__}: {exc}")
            raise

    async def execute_run(
        self, run_id: uuid.UUID, *, lease_owner: str | None = None
    ) -> ResearchResult | None:
        run = await self._repository.get_run(run_id)
        with _trace_run(run.id, run.conversation_id, run.kind, run.requested_mode):
            await self._repository.reset_attempt_outputs(run_id)
            await self._checkpoint(run_id, lease_owner)
            if run.kind == "research":
                return await self._execute_research(
                    run.id, run.conversation_id, run.query, lease_owner=lease_owner
                )
            if run.kind == "rewrite":
                return await self._execute_rewrite(
                    run.id, run.conversation_id, run.query, lease_owner=lease_owner
                )
            if run.kind == "message":
                if run.contextual_query:
                    mode = run.resolved_mode or run.requested_mode or "research"
                    contextual_query = run.contextual_query
                else:
                    mode, contextual_query = await self._route_message(
                        run.id,
                        run.conversation_id,
                        run.query,
                        requested_mode=run.requested_mode or "auto",
                        lease_owner=lease_owner,
                    )
                if mode == "research":
                    return await self._execute_research(
                        run.id,
                        run.conversation_id,
                        contextual_query,
                        lease_owner=lease_owner,
                        save_message=True,
                    )
                if mode == "rewrite":
                    return await self._execute_rewrite(
                        run.id,
                        run.conversation_id,
                        contextual_query,
                        lease_owner=lease_owner,
                        save_message=True,
                    )
                if mode == "answer":
                    await self._execute_answer(
                        run.id,
                        run.conversation_id,
                        contextual_query,
                        lease_owner=lease_owner,
                    )
                    return None
                raise ValueError(f"Unsupported resolved message mode: {mode}")
            raise ValueError(f"Unsupported run kind: {run.kind}")

    async def _route_message(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        content: str,
        *,
        requested_mode: str,
        lease_owner: str | None,
    ) -> tuple[str, str]:
        await self._repository.set_phase(
            run_id, "routing", message="Selecting the message workflow"
        )
        await self._checkpoint(run_id, lease_owner)
        if hasattr(self._repository, "list_conversation_messages"):
            await self._compact_memory_if_needed(run_id, conversation_id)
        if requested_mode != "auto":
            memory_summary, _memory = await self._repository.get_conversation_memory(
                conversation_id
            )
            await self._repository.set_resolved_mode(
                run_id,
                requested_mode,
                f"User explicitly selected {requested_mode}",
                automatic=False,
                contextual_query=content,
                memory_summary=(memory_summary + "\n" + content)[-4000:],
                active_topic=(
                    content[:500]
                    if requested_mode == "research"
                    else str(_memory.get("active_topic", "")) or content[:500]
                ),
            )
            return requested_mode, content
        has_evidence = await self._repository.conversation_has_evidence(conversation_id)
        if not has_evidence:
            fallback = _fallback_route_decision(content, "")
            if fallback.mode == "research":
                await self._repository.set_resolved_mode(
                    run_id,
                    "research",
                    "Explicit research intent in a conversation without saved evidence",
                    automatic=True,
                    contextual_query=content,
                    memory_summary=content[:2000],
                    active_topic=content[:500],
                )
                return "research", content
        memory_summary, _memory = await self._repository.get_conversation_memory(conversation_id)
        fast_decision = _fast_route_decision(
            content,
            memory_summary,
            has_evidence=has_evidence,
        )
        if fast_decision is not None:
            mode = fast_decision.mode
            active_topic = str(_memory.get("active_topic", ""))
            if mode == "research" and not _is_incremental_research_request(content, content):
                active_topic = content[:500]
            await self._repository.set_resolved_mode(
                run_id,
                mode,
                fast_decision.reason,
                automatic=True,
                contextual_query=content,
                memory_summary=(memory_summary + "\n" + content)[-4000:],
                active_topic=active_topic or content[:500],
                writing_preferences=list(_memory.get("writing_preferences", [])),
            )
            await self._repository.record_event(
                run_id,
                "fast_path_selected",
                f"Clear user intent bypassed model routing and selected {mode}",
                data={"mode": mode},
            )
            await self._checkpoint(run_id, lease_owner)
            return mode, content
        layered = await load_conversation_context(
            self._repository,
            conversation_id,
            current_run_id=run_id,
            query=content,
            retriever=getattr(self, "_retriever", None),
            recent_token_budget=getattr(self._settings, "recent_context_tokens", 8_000),
            retrieved_history_items=getattr(self._settings, "retrieved_history_items", 6),
            context_window_tokens=getattr(self._settings, "context_window_tokens", 64_000),
        )
        route_input = render_route_input(
            [*layered.relevant_history, *layered.recent_messages],
            content,
            layered.memory_summary,
        )
        await self._record_context_budget(run_id, "message_router", route_input)
        try:
            route_result = await run_validated_output(
                create_message_router_agent(self._settings),
                route_input,
                parse_route_decision,
                stage="message_router",
                max_structured_output_retries=self._settings.max_structured_output_retries,
                max_network_retries=self._settings.max_model_network_retries,
                retry_backoff_seconds=self._settings.model_retry_backoff_seconds,
                request_timeout_seconds=self._settings.stage_timeout_seconds,
                trace_include_sensitive_data=bool(
                    getattr(self._settings, "openai_trace_include_sensitive_data", False)
                ),
                on_retry=partial(self._repository.record_retry, run_id),
                max_input_tokens=self._input_budget_for_stage("message_router"),
            )
            await self._record_validated_usage(run_id, "message_router", route_result)
            decision = route_result.value
        except Exception as exc:
            decision = _fallback_route_decision(content, memory_summary)
            await self._repository.record_event(
                run_id,
                "stage_degraded",
                "Message interpretation unavailable; using deterministic routing fallback",
                data={"stage": "message_router", "error": str(exc)[:2000]},
            )
        mode = decision.mode if requested_mode == "auto" else requested_mode
        standalone_request = decision.standalone_request.strip() or content
        await self._repository.set_resolved_mode(
            run_id,
            mode,
            (
                decision.reason
                if requested_mode == "auto"
                else f"User explicitly selected {requested_mode}; context was resolved"
            ),
            automatic=requested_mode == "auto",
            contextual_query=standalone_request,
            memory_summary=decision.memory_summary or memory_summary,
            active_topic=decision.active_topic,
            writing_preferences=decision.writing_preferences,
        )
        await self._checkpoint(run_id, lease_owner)
        return mode, standalone_request

    async def _compact_memory_if_needed(
        self, run_id: uuid.UUID, conversation_id: uuid.UUID
    ) -> None:
        messages = await self._repository.list_conversation_messages(conversation_id)
        messages = [
            item
            for item in messages
            if item.run_id != run_id
            and not (
                item.role == "assistant"
                and item.details.get("mode") in {"research", "rewrite"}
            )
        ]
        total_tokens = sum(estimate_tokens(item.content) for item in messages)
        trigger = int(
            self._settings.context_window_tokens
            * self._settings.context_compaction_trigger_ratio
        )
        if total_tokens < trigger:
            return

        recent_ids: set[uuid.UUID] = set()
        recent_tokens = 0
        for item in reversed(messages):
            cost = estimate_tokens(item.content)
            if recent_ids and recent_tokens + cost > self._settings.recent_context_tokens:
                break
            recent_ids.add(item.id)
            recent_tokens += cost
        older = [item for item in messages if item.id not in recent_ids]
        snapshot = await self._repository.get_latest_memory_snapshot(conversation_id)
        if snapshot is not None and snapshot.through_message_id is not None:
            through_seen = False
            unsummarized = []
            for item in older:
                if through_seen:
                    unsummarized.append(item)
                elif item.id == snapshot.through_message_id:
                    through_seen = True
            older = unsummarized if through_seen else older
        if not older:
            return

        batch: list = []
        batch_tokens = 0
        max_batch_tokens = min(20_000, trigger)
        for item in older:
            cost = estimate_tokens(item.content)
            if batch and batch_tokens + cost > max_batch_tokens:
                break
            batch.append(item)
            batch_tokens += cost
        previous_summary, previous_state = await self._repository.get_conversation_memory(
            conversation_id
        )
        if snapshot is not None:
            previous_summary = snapshot.summary
            previous_state = {**snapshot.state, **previous_state}
        transcript = "\n\n".join(
            f"{item.role.upper()}: {item.content}" for item in batch
        )
        try:
            compaction_input = (
                f"Prior summary:\n{previous_summary or '(empty)'}\n\n"
                f"Prior structured state:\n"
                f"{json.dumps(previous_state, ensure_ascii=False)}\n\n"
                f"Older turns to incorporate:\n{transcript}"
            )
            await self._record_context_budget(run_id, "memory_compactor", compaction_input)
            result = await run_validated_output(
                create_memory_compactor_agent(self._settings),
                compaction_input,
                parse_session_memory,
                stage="memory_compactor",
                max_structured_output_retries=1,
                max_network_retries=1,
                retry_backoff_seconds=self._settings.model_retry_backoff_seconds,
                request_timeout_seconds=min(60.0, self._settings.stage_timeout_seconds),
                trace_include_sensitive_data=bool(
                    getattr(self._settings, "openai_trace_include_sensitive_data", False)
                ),
                on_retry=partial(self._repository.record_retry, run_id),
                max_input_tokens=self._input_budget_for_stage("memory_compactor"),
            )
            await self._record_validated_usage(run_id, "memory_compactor", result)
            memory = result.value
            summary = memory.summary
            summary_tokens = estimate_tokens(summary)
            if summary_tokens > self._settings.memory_summary_max_tokens:
                keep_ratio = self._settings.memory_summary_max_tokens / summary_tokens
                summary = summary[: max(500, int(len(summary) * keep_ratio))].rstrip()
                summary_tokens = estimate_tokens(summary)
            state = memory.model_dump(mode="json", exclude={"summary"})
            await self._repository.save_memory_snapshot(
                conversation_id,
                through_message_id=batch[-1].id,
                summary=summary,
                state=state,
                source_token_estimate=batch_tokens,
                summary_token_estimate=summary_tokens,
            )
            await self._repository.record_event(
                run_id,
                "context_compacted",
                "Older session turns compressed into a versioned memory snapshot",
                data={
                    "source_tokens": batch_tokens,
                    "summary_tokens": summary_tokens,
                    "raw_messages_preserved": True,
                },
            )
        except Exception as exc:
            await self._repository.record_event(
                run_id,
                "context_compaction_degraded",
                "Memory compaction unavailable; raw session messages were preserved",
                data={"error": f"{type(exc).__name__}: {exc}"[:1000]},
            )

    async def _execute_research(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        query: str,
        *,
        lease_owner: str | None,
        save_message: bool = False,
    ) -> ResearchResult:
        run = await self._repository.get_run(run_id)
        latest_report = await self._repository.get_latest_report(conversation_id)
        merge_existing = latest_report is not None and _is_incremental_research_request(
            run.query, query
        )
        existing_reference_numbers = (
            _extract_report_reference_numbers(latest_report.markdown)
            if merge_existing and latest_report is not None
            else {}
        )
        if merge_existing:
            await self._repository.record_event(
                run_id,
                "incremental_research",
                "New evidence will be merged into the current report",
                data={"base_report_version": latest_report.version},
            )
        if run.plan:
            plan = ResearchPlan.model_validate(run.plan)
            await self._repository.record_event(
                run_id, "checkpoint_resumed", "Reusing the persisted research plan"
            )
        else:
            await self._repository.set_phase(run_id, "planning", message="Generating search plan")
            await self._checkpoint(run_id, lease_owner)
            try:
                await self._record_context_budget(run_id, "planner", query)
                plan_result = await run_validated_output(
                    create_planner_agent(self._settings, fast=merge_existing),
                    query,
                    lambda output: _validate_research_plan(output, query),
                    stage="planner",
                    max_structured_output_retries=self._settings.max_structured_output_retries,
                    max_network_retries=self._settings.max_model_network_retries,
                    retry_backoff_seconds=self._settings.model_retry_backoff_seconds,
                    request_timeout_seconds=self._settings.stage_timeout_seconds,
                    trace_include_sensitive_data=bool(
                        getattr(self._settings, "openai_trace_include_sensitive_data", False)
                    ),
                    on_retry=partial(self._repository.record_retry, run_id),
                    max_input_tokens=self._input_budget_for_stage("planner"),
                )
                await self._record_validated_usage(run_id, "planner", plan_result)
                plan = plan_result.value
            except StructuredOutputRepairExhausted as exc:
                plan = _fallback_research_plan(query)
                await self._repository.record_event(
                    run_id,
                    "stage_degraded",
                    "Planner repair exhausted; using a bounded fallback plan",
                    data={"stage": "planner", "error": str(exc)[:2000]},
                )
            plan.queries = plan.queries[: self._settings.max_search_queries]
            await self._repository.save_plan(run_id, plan.model_dump(mode="json"))
            await self._repository.save_checkpoint(run_id, plan_complete=True)
            await self._stage_boundary(DURABLE_BOUNDARY_AFTER_PLANNING, run_id)

        budget = infer_research_budget(
            query,
            plan,
            self._settings,
            incremental=merge_existing,
        )
        await self._repository.record_event(
            run_id,
            "research_budget",
            "Research budget adapted to the requested breadth and deliverable",
            data={
                "max_iterations": budget.max_iterations,
                "max_total_queries": budget.max_total_queries,
                "min_sources": budget.min_sources,
                "writing_chunk_limit": budget.writing_chunk_limit,
            },
        )

        checkpoint = dict((await self._repository.get_run(run_id)).checkpoint or {})
        iterations = int(checkpoint.get("research_iterations", 0))
        used_queries = list(checkpoint.get("completed_queries", []))
        query_payload = checkpoint.get("research_queries")
        research_queries = (
            [SearchQuery.model_validate(item) for item in query_payload]
            if query_payload
            else list(plan.queries)
        )
        adaptive_research_complete = bool(checkpoint.get("adaptive_research_complete", False))

        def remember_queries(items: list[SearchQuery]) -> None:
            known = {item.query for item in research_queries}
            for item in items:
                if item.query not in known:
                    research_queries.append(item)
                    known.add(item.query)

        remember_queries(
            [
                SearchQuery.model_validate(item)
                for item in checkpoint.get("adaptive_queries", [])
            ]
        )
        pending_payload = checkpoint.get("next_queries")
        pending = (
            [SearchQuery.model_validate(item) for item in pending_payload]
            if pending_payload
            else list(plan.queries)
        )
        remember_queries(pending)
        research_readiness = float(checkpoint.get("research_readiness", 0.0))
        while pending and iterations < budget.max_iterations:
            remaining_budget = budget.max_total_queries - len(used_queries)
            if remaining_budget <= 0:
                break
            pending = [item for item in pending if item.query not in used_queries][
                : min(self._settings.max_search_queries, remaining_budget)
            ]
            remember_queries(pending)
            if not pending:
                break
            iteration = iterations + 1
            await self._repository.set_phase(
                run_id,
                "searching",
                message=f"Research iteration {iteration}: running {len(pending)} searches",
                data={"iteration": iteration, "queries": [item.query for item in pending]},
            )
            with custom_span(
                "research.search",
                data={"iteration": iteration, "query_count": len(pending)},
            ):
                async with asyncio.timeout(self._settings.stage_timeout_seconds):
                    discovered = await self._discover(
                        pending,
                        query,
                        run_id=run_id,
                        max_sources=budget.max_sources_per_iteration,
                    )
            await self._checkpoint(run_id, lease_owner)

            inserted_evidence = 0
            if discovered:
                await self._repository.set_phase(
                    run_id,
                    "fetching",
                    message=f"Research iteration {iteration}: fetching source documents",
                    data={"iteration": iteration, "candidate_count": len(discovered)},
                )
                with custom_span(
                    "research.fetch",
                    data={"iteration": iteration, "candidate_count": len(discovered)},
                ):
                    async with asyncio.timeout(self._settings.stage_timeout_seconds):
                        inserted_evidence = await self._fetch_and_store(
                            conversation_id, run_id, discovered
                        )
            else:
                await self._repository.record_event(
                    run_id,
                    "stage_degraded",
                    "A research iteration returned no usable source URLs",
                    data={"iteration": iteration},
                )
            await self._checkpoint(run_id, lease_owner)
            if inserted_evidence > 0:
                await self._stage_boundary(DURABLE_BOUNDARY_AFTER_EVIDENCE, run_id)
            used_queries.extend(item.query for item in pending)
            iterations = iteration

            evidence = await self._select_research_anchors(
                query,
                plan.research_questions,
                await self._repository.list_evidence(conversation_id),
                limit=budget.anchor_evidence_limit,
                research_queries=research_queries,
            )
            source_count = len({item.source_id for item in evidence})
            with custom_span(
                "research.coverage",
                data={"iteration": iteration, "source_count": source_count},
            ):
                assessment, coverage_matrix = await self._assess_research(
                    run_id,
                    query,
                    plan,
                    evidence,
                    iteration=iteration,
                    min_sources=budget.min_sources,
                    research_queries=research_queries,
                )
            enough_sources = coverage_matrix.relevant_source_count >= budget.min_sources
            research_readiness = min(
                coverage_matrix.coverage_ratio,
                min(
                    1.0,
                    coverage_matrix.relevant_source_count / max(1, budget.min_sources),
                ),
            )
            pending = (
                [] if assessment.sufficient and enough_sources else assessment.follow_up_queries
            )
            pending = [item for item in pending if item.query not in used_queries]
            remember_queries(pending)
            await self._repository.save_checkpoint(
                run_id,
                research_iterations=iterations,
                completed_queries=used_queries,
                research_queries=[item.model_dump(mode="json") for item in research_queries],
                next_queries=[item.model_dump(mode="json") for item in pending],
                coverage=assessment.model_dump(mode="json"),
                evidence_coverage=coverage_matrix.model_dump(mode="json"),
                evidence_source_count=source_count,
                relevant_evidence_source_count=coverage_matrix.relevant_source_count,
                research_readiness=research_readiness,
                adaptive_research_complete=adaptive_research_complete,
            )
            if assessment.sufficient and enough_sources:
                break

            adaptive_budget = budget.max_total_queries - len(used_queries)
            if (
                not adaptive_research_complete
                and iterations < budget.max_iterations
                and adaptive_budget > 0
            ):
                adaptive_queries = await self._run_adaptive_research(
                    conversation_id,
                    run_id,
                    query,
                    plan,
                    coverage_matrix,
                    budget,
                    used_queries,
                    lease_owner=lease_owner,
                )
                adaptive_research_complete = True
                remember_queries(adaptive_queries)
                if adaptive_queries:
                    iterations += 1
                    evidence = await self._select_research_anchors(
                        query,
                        plan.research_questions,
                        await self._repository.list_evidence(conversation_id),
                        limit=budget.anchor_evidence_limit,
                        research_queries=research_queries,
                    )
                    source_count = len({item.source_id for item in evidence})
                    assessment, coverage_matrix = await self._assess_research(
                        run_id,
                        query,
                        plan,
                        evidence,
                        iteration=iterations,
                        min_sources=budget.min_sources,
                        research_queries=research_queries,
                    )
                    enough_sources = coverage_matrix.relevant_source_count >= budget.min_sources
                    research_readiness = min(
                        coverage_matrix.coverage_ratio,
                        min(
                            1.0,
                            coverage_matrix.relevant_source_count
                            / max(1, budget.min_sources),
                        ),
                    )
                pending = (
                    []
                    if assessment.sufficient and enough_sources
                    else assessment.follow_up_queries
                )
                pending = [item for item in pending if item.query not in used_queries]
                remember_queries(pending)
                await self._repository.save_checkpoint(
                    run_id,
                    research_iterations=iterations,
                    completed_queries=used_queries,
                    research_queries=[
                        item.model_dump(mode="json") for item in research_queries
                    ],
                    next_queries=[item.model_dump(mode="json") for item in pending],
                    coverage=assessment.model_dump(mode="json"),
                    evidence_coverage=coverage_matrix.model_dump(mode="json"),
                    evidence_source_count=source_count,
                    relevant_evidence_source_count=coverage_matrix.relevant_source_count,
                    research_readiness=research_readiness,
                    adaptive_research_complete=True,
                )
                await self._checkpoint(run_id, lease_owner)
                if assessment.sufficient and enough_sources:
                    break

        all_evidence = await self._repository.list_evidence(conversation_id)
        evidence = await self._select_research_anchors(
            query,
            plan.research_questions,
            all_evidence,
            limit=budget.anchor_evidence_limit,
            research_queries=research_queries,
        )
        if existing_reference_numbers:
            evidence = _include_report_reference_anchors(
                evidence,
                all_evidence,
                set(existing_reference_numbers),
                limit=budget.anchor_evidence_limit,
            )
        if not evidence:
            if save_message:
                await self._save_insufficient_evidence(conversation_id, run_id, "research")
                return None  # type: ignore[return-value]
            raise RuntimeError("No source could be converted into evidence")
        context_plan = plan.model_copy(deep=True)
        context_plan.queries = research_queries
        with custom_span(
            "research.context",
            data={"anchor_count": len(evidence)},
        ):
            writing_evidence = await assemble_research_evidence(
                self._repository,
                conversation_id,
                query,
                context_plan,
                evidence,
                budget,
                required_source_urls=set(existing_reference_numbers),
                retriever=getattr(self, "_retriever", None),
            )
        await self._repository.record_event(
            run_id,
            "context_assembled",
            "Source-aware writing context assembled from saved documents",
            data={
                "anchor_chunks": len(evidence),
                "writing_chunks": len(writing_evidence),
                "writing_sources": len({item.source_id for item in writing_evidence}),
            },
        )
        await self._stage_boundary(DURABLE_BOUNDARY_BEFORE_WRITING, run_id)
        return await self._write_verify_and_save(
            conversation_id,
            run_id,
            query,
            writing_evidence,
            phase="writing",
            message=f"Synthesizing {len(evidence)} relevant saved evidence chunks",
            lease_owner=lease_owner,
            save_message=save_message,
            plan=context_plan,
            research_iterations=max(1, iterations),
            search_queries=used_queries,
            budget=budget,
            base_report=(latest_report.markdown if merge_existing else None),
            preferred_reference_numbers=existing_reference_numbers,
            fast_writer=merge_existing,
            evidence_coverage=research_readiness,
        )

    async def _execute_rewrite(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        instruction: str,
        *,
        lease_owner: str | None,
        save_message: bool = False,
    ) -> ResearchResult | None:
        latest_report = await self._repository.get_latest_report(conversation_id)
        if latest_report is None:
            if save_message:
                await self._save_insufficient_evidence(conversation_id, run_id, "rewrite")
                return None
            raise RuntimeError("This conversation has no report to edit")

        context = await load_conversation_context(
            self._repository,
            conversation_id,
            current_run_id=run_id,
            evidence=[],
            message_limit=4,
            query=instruction,
            retriever=getattr(self, "_retriever", None),
            recent_token_budget=getattr(self._settings, "recent_context_tokens", 8_000),
            retrieved_history_items=getattr(self._settings, "retrieved_history_items", 6),
            context_window_tokens=getattr(self._settings, "context_window_tokens", 64_000),
        )
        await self._repository.set_phase(
            run_id, "editing", message="Editing the current report in one model pass"
        )
        editing_context = context.render(
            include_report=True,
            include_evidence=False,
            include_messages=False,
        )
        result = await self._run_text_agent(
            run_id,
            "report_editor",
            create_report_editor_agent(self._settings),
            (
                f"Editing instruction:\n{instruction}\n\n"
                f"Language requirement: {_response_language_instruction(instruction)}\n\n"
                f"{editing_context}\n\n"
                "Return the complete edited report only."
            ),
        )
        edited = _preserve_report_bibliography(
            str(result.final_output).strip(), latest_report.markdown
        )
        if not edited:
            raise RuntimeError("Report editor returned empty text")

        await self._checkpoint(run_id, lease_owner)
        quality_status = "edited"
        report = await self._repository.save_report(
            conversation_id,
            run_id,
            edited,
            quality_status=quality_status,
        )
        report_path = self._write_report_artifact(conversation_id, report.version, edited)
        if save_message:
            await self._repository.save_assistant_message(
                conversation_id,
                run_id,
                edited,
                details={
                    "mode": "rewrite",
                    "report_version": report.version,
                    "report_path": str(report_path.resolve()),
                    "quality_status": quality_status,
                },
            )
        await self._repository.set_phase(
            run_id, "edited", message="Edited report saved as a new version"
        )
        await self._repository.complete(run_id)
        retry_counts = await self._repository.get_retry_counts(run_id)
        usage = await self._repository.get_usage_counts(run_id)
        return ResearchResult(
            conversation_id=conversation_id,
            run_id=run_id,
            report_version=report.version,
            report_path=str(report_path.resolve()),
            audit_path=None,
            metrics=None,
            retry_counts=retry_counts,
            usage=usage,
            quality_status=quality_status,
            quality_warning=None,
        )

    async def _execute_answer(
        self,
        run_id: uuid.UUID,
        conversation_id: uuid.UUID,
        question: str,
        *,
        lease_owner: str | None,
    ) -> None:
        evidence = await self._select_evidence_hybrid(
            question, await self._repository.list_evidence(conversation_id), limit=6
        )
        context = await load_conversation_context(
            self._repository,
            conversation_id,
            current_run_id=run_id,
            evidence=evidence,
            query=question,
            retriever=getattr(self, "_retriever", None),
            recent_token_budget=getattr(self._settings, "recent_context_tokens", 8_000),
            retrieved_history_items=getattr(self._settings, "retrieved_history_items", 6),
            context_window_tokens=getattr(self._settings, "context_window_tokens", 64_000),
        )
        evidence_context, references = _render_evidence_context(
            evidence,
            max_chunks=6,
            max_chunks_per_source=1,
            max_tokens=min(
                6_000,
                getattr(self._settings, "max_evidence_context_tokens", 24_000),
            ),
        )
        await self._repository.set_phase(
            run_id, "answering", message="Answering from conversation context"
        )
        report_context = _select_report_context(
            context.current_report,
            question,
            token_budget=max(1_000, self._input_budget_for_stage("conversation_answer") // 2),
        )
        budgeted_prompt = assemble_prompt_sections(
            [
                PromptSection(
                    "request",
                    f"Newest user message:\n{question}",
                    priority=100,
                    required=True,
                ),
                PromptSection(
                    "language",
                    f"Language requirement: {_response_language_instruction(question)}",
                    priority=100,
                    required=True,
                ),
                PromptSection(
                    "session_context",
                    context.render(include_report=False, include_evidence=False),
                    priority=80,
                    preserve="tail",
                ),
                PromptSection(
                    "current_report",
                    f"Relevant current report sections:\n{report_context or '(none)'}",
                    priority=70,
                ),
                PromptSection(
                    "evidence",
                    "Saved source excerpts with citation labels:\n"
                    + (evidence_context or "(none)"),
                    priority=60,
                ),
                PromptSection(
                    "instruction",
                    "Return the direct response only.",
                    priority=100,
                    required=True,
                ),
            ],
            max_input_tokens=self._input_budget_for_stage("conversation_answer"),
        )
        if budgeted_prompt.trimmed_sections or budgeted_prompt.omitted_sections:
            await self._record_context_budget(
                run_id,
                "conversation_answer",
                budgeted_prompt.text,
                trimmed_sections=budgeted_prompt.trimmed_sections,
                omitted_sections=budgeted_prompt.omitted_sections,
            )
        result = await self._run_text_agent(
            run_id,
            "conversation_answer",
            create_answer_agent(self._settings),
            budgeted_prompt.text,
        )
        response = str(result.final_output).strip()
        cited = {int(value) for value in re.findall(r"\[(\d+)]", response)}
        if cited and cited.issubset(references):
            response = _render_bibliography(response, references)
        await self._checkpoint(run_id, lease_owner)
        await self._repository.save_assistant_message(
            conversation_id,
            run_id,
            response,
            details={
                "mode": "answer",
                "quality_status": "answered",
            },
        )
        await self._repository.set_phase(
            run_id,
            "answered",
            message="Conversation response saved",
        )
        await self._repository.complete(run_id)

    async def _save_insufficient_evidence(
        self, conversation_id: uuid.UUID, run_id: uuid.UUID, mode: str
    ) -> None:
        message = (
            "当前会话还没有可用于回答或改写的 Evidence。"
            "请切换到 research 模式先完成一轮调研，然后继续当前会话。"
        )
        await self._repository.save_assistant_message(
            conversation_id,
            run_id,
            message,
            details={
                "mode": mode,
                "quality_status": "insufficient_evidence",
                "quality_warning": message,
            },
        )
        await self._repository.complete(run_id, status="insufficient_evidence")

    async def _checkpoint(self, run_id: uuid.UUID, lease_owner: str | None = None) -> None:
        if lease_owner is not None and not await self._repository.lease_is_owned(
            run_id, lease_owner
        ):
            raise RunLeaseLost(f"Worker no longer owns run lease: {run_id}")
        if await self._repository.cancellation_requested(run_id):
            raise RunCancelled(f"Run cancellation requested: {run_id}")

    async def _write_verify_and_save(
        self,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        request: str,
        evidence: list[EvidenceView],
        *,
        phase: str,
        message: str,
        lease_owner: str | None = None,
        save_message: bool = False,
        plan: ResearchPlan | None = None,
        research_iterations: int = 1,
        search_queries: list[str] | None = None,
        budget: ResearchBudget | None = None,
        base_report: str | None = None,
        preferred_reference_numbers: dict[str, int] | None = None,
        fast_writer: bool = False,
        evidence_coverage: float = 1.0,
    ) -> ResearchResult:
        await self._repository.set_phase(run_id, phase, message=message)
        layered_context = await load_conversation_context(
            self._repository,
            conversation_id,
            current_run_id=run_id,
            query=request,
            retriever=getattr(self, "_retriever", None),
            recent_token_budget=getattr(self._settings, "recent_context_tokens", 8_000),
            retrieved_history_items=getattr(self._settings, "retrieved_history_items", 6),
            context_window_tokens=getattr(self._settings, "context_window_tokens", 64_000),
        )
        writing_evidence = (
            evidence
            if budget is not None
            else _prioritize_evidence_for_writing(
                evidence, plan or _fallback_research_plan(request)
            )
        )
        written = await self._write(
            run_id,
            request,
            writing_evidence,
            writing_plan=plan or _fallback_research_plan(request),
            conversation_context=layered_context.render(
                include_report=False, include_evidence=False
            ),
            max_evidence_chunks=(budget.writing_chunk_limit if budget else 24),
            max_chunks_per_source=(budget.chunks_per_source if budget else 3),
            base_report=base_report,
            preferred_reference_numbers=preferred_reference_numbers,
            fast_model=fast_writer,
            evidence_coverage=evidence_coverage,
            section_writing=bool(budget and budget.section_writing),
            material_caveats=list(
                ((await self._repository.get_run(run_id)).checkpoint or {})
                .get("coverage", {})
                .get("contradictions", [])
            ),
        )
        await self._checkpoint(run_id, lease_owner)
        await self._repository.set_phase(
            run_id,
            "verifying",
            message="Running fast citation and source-quality checks",
        )
        with custom_span(
            "research.quality_check",
            data={"reference_count": len(written.references)},
        ):
            audit = await self._audit(
                run_id,
                written.markdown,
                written.references,
                research_iterations=research_iterations,
                search_queries=search_queries or [],
                evidence_source_count=len({item.source_id for item in evidence}),
                research_question_count=written.research_question_count,
                planned_question_coverage=written.planned_question_coverage,
                research_questions=written.research_questions,
            )
        repaired = await self._soft_grounding_repair(
            run_id,
            request,
            written,
            audit,
            plan or _fallback_research_plan(request),
        )
        if repaired.markdown != written.markdown:
            written = repaired
            audit = await self._audit(
                run_id,
                written.markdown,
                written.references,
                research_iterations=research_iterations,
                search_queries=search_queries or [],
                evidence_source_count=len({item.source_id for item in evidence}),
                research_question_count=written.research_question_count,
                planned_question_coverage=written.planned_question_coverage,
                research_questions=written.research_questions,
            )
        await self._checkpoint(run_id, lease_owner)
        quality_status, quality_warning = _final_quality(written, audit)
        report = await self._repository.save_report(
            conversation_id,
            run_id,
            written.markdown,
            quality_status=quality_status,
            quality_warning=quality_warning,
        )
        await self._repository.save_report_audit(report.id, audit)
        report_path = self._write_report_artifact(conversation_id, report.version, written.markdown)
        audit_path = self._write_audit_artifact(conversation_id, report.version, audit)
        if save_message:
            await self._repository.save_assistant_message(
                conversation_id,
                run_id,
                written.markdown,
                details={
                    "mode": "rewrite" if phase == "rewriting" else "research",
                    "report_version": report.version,
                    "report_path": str(report_path.resolve()),
                    "audit_path": str(audit_path.resolve()),
                    "quality_status": quality_status,
                    "quality_warning": quality_warning,
                },
            )
        await self._repository.set_phase(
            run_id,
            (
                "verified"
                if quality_status == "verified"
                else "checked"
                if quality_status == "citation_integrity_checked"
                else "draft_saved"
            ),
            message=(
                "Citation audit completed"
                if quality_status == "verified"
                else "Fast citation integrity check completed"
                if quality_status == "citation_integrity_checked"
                else "Unverified report draft saved"
            ),
            data=audit.metrics.model_dump(mode="json"),
        )
        await self._repository.complete(
            run_id,
            status=("needs_revision" if quality_status == "needs_revision" else "completed"),
        )
        retry_counts = await self._repository.get_retry_counts(run_id)
        usage = await self._repository.get_usage_counts(run_id)
        return ResearchResult(
            conversation_id=conversation_id,
            run_id=run_id,
            report_version=report.version,
            report_path=str(report_path.resolve()),
            audit_path=str(audit_path.resolve()),
            metrics=audit.metrics,
            retry_counts=retry_counts,
            usage=usage,
            quality_status=quality_status,
            quality_warning=quality_warning,
        )

    async def _discover(
        self,
        queries: list[SearchQuery],
        request: str = "",
        *,
        run_id: uuid.UUID | None = None,
        max_sources: int | None = None,
    ) -> dict[str, tuple[SearchResult, set[str]]]:
        search_provider = self._search or TavilySearchProvider(self._settings.tavily_key)

        async def search_one(item: SearchQuery) -> tuple[str, list[SearchResult]]:
            query = item.query
            try:
                supports_time_range = "time_range" in inspect.signature(
                    search_provider.search
                ).parameters
                if item.freshness != "none" and supports_time_range:
                    results = await search_provider.search(
                        query,
                        self._settings.max_results_per_query,
                        time_range=item.freshness,
                    )
                else:
                    results = await search_provider.search(
                        query, self._settings.max_results_per_query
                    )
                return query, results
            except Exception as exc:
                if run_id is not None:
                    await self._repository.record_event(
                        run_id,
                        "search_query_failed",
                        "One search query failed; remaining queries will continue",
                        data={"query": query, "error": f"{type(exc).__name__}: {exc}"[:2000]},
                    )
                return query, []

        search_results = await asyncio.gather(*(search_one(item) for item in queries))
        candidates: dict[str, tuple[SearchResult, set[str]]] = {}
        for direct_url in re.findall(r"https?://[^\s>)\]}]+", request):
            try:
                canonical = canonicalize_url(direct_url.rstrip(".,;，。"))
            except ValueError:
                continue
            candidates[canonical] = (
                SearchResult(title="User-provided source", url=canonical, score=1.0),
                {"user-provided URL"},
            )
        for query, results in search_results:
            for result in results:
                try:
                    canonical = canonicalize_url(result.url)
                except ValueError:
                    continue
                if canonical in candidates:
                    candidates[canonical][1].add(query)
                else:
                    candidates[canonical] = (result, {query})

        preferences_by_query = {
            item.query: {value.lower() for value in item.preferred_source_types}
            for item in queries
        }

        def discovery_score(
            item: tuple[str, tuple[SearchResult, set[str]]],
        ) -> float:
            url, (result, matched_queries) = item
            if "user-provided URL" in matched_queries:
                return 1.0
            quality = assess_source_quality(url, result.title)
            preferences = {
                value
                for query in matched_queries
                for value in preferences_by_query.get(query, set())
            }
            prefers_authority = any(
                marker in value
                for value in preferences
                for marker in ("official", "standard", "primary", "paper", "research")
            )
            preference_match = 1.0 if prefers_authority and quality.is_primary else 0.0
            return (
                0.3 * (result.score or 0.0)
                + 0.55 * quality.score
                + 0.15 * preference_match
            )

        ranked = sorted(
            candidates.items(),
            key=discovery_score,
            reverse=True,
        )
        selected: dict[str, tuple[SearchResult, set[str]]] = {}
        host_counts: defaultdict[str, int] = defaultdict(int)
        for url, value in ranked:
            host = urlsplit(url).hostname or ""
            if host_counts[host] >= 2:
                continue
            selected[url] = value
            host_counts[host] += 1
            if len(selected) >= (max_sources or self._settings.max_sources_per_run):
                break
        return selected

    async def _fetch_and_store(
        self,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        discovered: dict[str, tuple[SearchResult, set[str]]],
    ) -> int:
        semaphore = asyncio.Semaphore(self._settings.fetch_concurrency)

        async def fetch_one(
            url: str, result: SearchResult, queries: set[str]
        ) -> tuple[FetchedDocument | None, set[str], str, str | None]:
            async with semaphore:
                try:
                    document = await self._fetcher.fetch(url, result.title)
                    return document, queries, url, None
                except Exception as exc:
                    return None, queries, url, f"{type(exc).__name__}: {exc}"

        fetched = await asyncio.gather(
            *(fetch_one(url, result, queries) for url, (result, queries) in discovered.items())
        )
        failed_urls = [url for document, _queries, url, _error in fetched if document is None]
        extracted_by_url: dict[str, str] = {}
        if failed_urls and self._content_extractor is not None:
            try:
                extracted = await self._content_extractor.extract(failed_urls)
                extracted_by_url = {
                    canonicalize_url(url): text for url, text in extracted.items()
                }
            except Exception as exc:
                await self._repository.record_event(
                    run_id,
                    "source_fetch_fallback_failed",
                    "The source-text fallback could not recover failed documents",
                    data={"error": f"{type(exc).__name__}: {exc}"[:2000]},
                )
        total = 0
        for item in fetched:
            document, queries, url, error = item
            if document is None and url in extracted_by_url:
                result = discovered[url][0]
                document = document_from_extracted_text(
                    url,
                    result.title,
                    extracted_by_url[url],
                )
                await self._repository.record_event(
                    run_id,
                    "source_fetch_fallback",
                    "A blocked source was recovered through Tavily Extract",
                    data={"url": url},
                )
            if document is None:
                await self._repository.record_event(
                    run_id,
                    "source_fetch_failed",
                    "A discovered source could not be converted into Evidence",
                    data={"url": url, "error": (error or "unknown")[:2000]},
                )
                continue
            document_chunks = chunk_document(document.text)
            passage_chunks = [
                chunk for chunk in document_chunks if chunk.chunk_type == "passage"
            ]
            if not passage_chunks:
                await self._repository.record_event(
                    run_id,
                    "source_parse_failed",
                    "A fetched source produced no usable Evidence chunks",
                    data={"url": url, "content_type": document.content_type},
                )
                continue
            for query in queries:
                ranked_result = await self._retriever.rank(
                    query,
                    [
                        render_chunk_for_retrieval(chunk.content, chunk.heading_path)
                        for chunk in passage_chunks
                    ],
                    self._settings.max_evidence_per_query,
                )
                ranked = [
                    (passage_chunks[item.ordinal].ordinal, item.score)
                    for item in ranked_result.items
                ]
                if ranked_result.degraded_reason:
                    await self._repository.record_event(
                        run_id,
                        "retrieval_degraded",
                        "Neural retrieval unavailable; BM25 result retained",
                        data={"error": ranked_result.degraded_reason},
                    )
                total += await self._repository.save_document_evidence(
                    conversation_id=conversation_id,
                    run_id=run_id,
                    document=document,
                    query=query,
                    document_chunks=document_chunks,
                    ranked_chunks=ranked,
                )
        return total

    async def _run_adaptive_research(
        self,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        request: str,
        plan: ResearchPlan,
        coverage: EvidenceCoverageMatrix,
        budget: ResearchBudget,
        used_queries: list[str],
        *,
        lease_owner: str | None,
    ) -> list[SearchQuery]:
        remaining_queries = budget.max_total_queries - len(used_queries)
        max_search_calls = min(3, max(0, remaining_queries))
        if max_search_calls <= 0:
            return []
        adaptive_queries: list[SearchQuery] = []
        inspect_calls = 0

        @function_tool(strict_mode=False, timeout=min(75.0, self._settings.stage_timeout_seconds))
        async def search_and_store(
            query: str,
            question_number: int,
            purpose: str = "Fill a material evidence gap",
            freshness: str = "none",
        ) -> str:
            """Search one focused query, fetch full sources, and persist new evidence.

            Args:
                query: A concise web search query, preferably in the source language.
                question_number: The 1-based research question this query should cover.
                purpose: Why this search can improve the report.
                freshness: none, month, or year.
            """
            normalized = query.strip()[:300]
            if len(adaptive_queries) >= max_search_calls:
                return "Search budget exhausted. Finish the research turn."
            if len(used_queries) >= budget.max_total_queries:
                return "Total query budget exhausted. Finish the research turn."
            if normalized in used_queries or any(
                item.query.casefold() == normalized.casefold() for item in adaptive_queries
            ):
                return "Duplicate query rejected; choose a materially different evidence gap."
            if not 1 <= question_number <= max(1, len(plan.research_questions)):
                return "Invalid research question number."
            item = SearchQuery(
                query=normalized,
                purpose=(purpose.strip() or "Fill a material evidence gap")[:500],
                language="Chinese" if _contains_cjk(normalized) else "English",
                preferred_source_types=["paper", "official documentation", "primary source"],
                question_numbers=[question_number],
                freshness=(freshness if freshness in {"none", "month", "year"} else "none"),
            )
            adaptive_queries.append(item)
            used_queries.append(item.query)
            await self._repository.set_phase(
                run_id,
                "adaptive_searching",
                message=f"Adaptive Research Agent searching for question {question_number}",
                data={"query": item.query, "question_number": question_number},
            )
            discovered = await self._discover(
                [item],
                request,
                run_id=run_id,
                max_sources=min(4, budget.max_sources_per_iteration),
            )
            inserted = (
                await self._fetch_and_store(conversation_id, run_id, discovered)
                if discovered
                else 0
            )
            await self._repository.save_checkpoint(
                run_id,
                completed_queries=used_queries,
                adaptive_queries=[value.model_dump(mode="json") for value in adaptive_queries],
            )
            sources = [
                {
                    "title": result.title[:200],
                    "url": url,
                    "quality": assess_source_quality(url, result.title).category,
                }
                for url, (result, _matched) in list(discovered.items())[:4]
            ]
            return json.dumps(
                {
                    "query": item.query,
                    "saved_evidence_chunks": inserted,
                    "discovered_sources": sources,
                    "remaining_query_budget": budget.max_total_queries - len(used_queries),
                },
                ensure_ascii=False,
            )

        @function_tool(strict_mode=False)
        async def inspect_evidence(question_number: int) -> str:
            """Inspect compact saved evidence for one research question.

            Args:
                question_number: The 1-based research question to inspect.
            """
            nonlocal inspect_calls
            if inspect_calls >= 2:
                return "Evidence inspection limit reached."
            inspect_calls += 1
            if not 1 <= question_number <= max(1, len(plan.research_questions)):
                return "Invalid research question number."
            question = plan.research_questions[question_number - 1]
            evidence = await self._select_evidence_hybrid(
                question,
                await self._repository.list_evidence(conversation_id),
                limit=4,
            )
            cards = []
            suspicious_count = 0
            for item in evidence:
                excerpt, suspicious = safe_tool_excerpt(item.content)
                suspicious_count += suspicious
                cards.append(
                    {
                        "title": item.title[:200],
                        "url": item.url,
                        "quality": assess_source_quality(item.url, item.title).category,
                        "excerpt": render_untrusted_source_data(excerpt),
                        "instruction_like_text_removed": suspicious,
                    }
                )
            if suspicious_count:
                await self._repository.record_event(
                    run_id,
                    "source_instruction_boundary",
                    "Instruction-like source text was omitted from Adaptive Research Agent tools",
                    data={"question_number": question_number, "source_count": suspicious_count},
                )
            return json.dumps(
                {"question": question, "saved_evidence": cards},
                ensure_ascii=False,
            )

        await self._repository.set_phase(
            run_id,
            "adaptive_researching",
            message="Adaptive Research Agent refining material evidence gaps",
            data={"max_search_calls": max_search_calls},
        )
        try:
            result = await self._run_text_agent(
                run_id,
                "adaptive_research_agent",
                create_adaptive_research_agent(
                    self._settings,
                    [search_and_store, inspect_evidence],
                ),
                (
                    f"Research request:\n{request}\n\n"
                    f"Research plan:\n{plan.model_dump_json()}\n\n"
                    f"Current evidence coverage matrix:\n{coverage.model_dump_json()}\n\n"
                    f"Remaining query budget: {remaining_queries}; maximum searches in this "
                    "agent turn: "
                    f"{max_search_calls}. Search only for material weak or missing questions. "
                    "You must call search_and_store at least once when a material gap remains."
                ),
                max_turns=6,
                max_network_retries=0,
            )
            await self._repository.record_event(
                run_id,
                "adaptive_research_completed",
                "Adaptive Research Agent finished its bounded tool loop",
                data={
                    "queries": [item.query for item in adaptive_queries],
                    "summary": str(result.final_output)[:1000],
                },
            )
        except Exception as exc:
            await self._repository.record_event(
                run_id,
                "stage_degraded",
                "Adaptive Research Agent unavailable; deterministic follow-up search retained",
                data={"stage": "adaptive_research_agent", "error": str(exc)[:1000]},
            )
        await self._checkpoint(run_id, lease_owner)
        return adaptive_queries

    async def _select_evidence_hybrid(
        self, query: str, evidence: list[EvidenceView], *, limit: int
    ) -> list[EvidenceView]:
        if not evidence:
            return []
        retriever = getattr(self, "_retriever", None)
        if retriever is None:
            return self._select_evidence(query, evidence, limit)
        result = await retriever.rank(query, [item.content for item in evidence], limit)
        return [evidence[item.ordinal] for item in result.items]

    async def _select_research_anchors(
        self,
        request: str,
        questions: list[str],
        evidence: list[EvidenceView],
        *,
        limit: int,
        research_queries: list[SearchQuery],
    ) -> list[EvidenceView]:
        if not evidence:
            return []
        signal = "\n".join([request, *questions, *(item.query for item in research_queries)])
        result = await self._retriever.rank(signal, [item.content for item in evidence], limit)
        selected = [evidence[item.ordinal] for item in result.items]
        # Keep query-to-question anchors even if a dense model is temporarily unavailable.
        mapped = _select_research_anchors(
            request,
            questions,
            evidence,
            limit=limit,
            research_queries=research_queries,
        )
        by_key = {(item.source_id, item.ordinal): item for item in [*selected, *mapped]}
        return list(by_key.values())[:limit]

    async def _record_validated_usage(self, run_id: uuid.UUID, stage: str, result: object) -> None:
        await self._repository.record_model_usage(
            run_id,
            stage,
            requests=int(getattr(result, "requests", 0)),
            input_tokens=int(getattr(result, "input_tokens", 0)),
            output_tokens=int(getattr(result, "output_tokens", 0)),
            total_tokens=int(getattr(result, "total_tokens", 0)),
        )

    def _input_budget_for_stage(self, stage: str) -> int:
        output_reserve = getattr(self._settings, "fast_router_max_output_tokens", 1_500)
        if stage == "planner":
            output_reserve = getattr(self._settings, "planner_max_output_tokens", 6_000)
        elif stage == "synthesis":
            output_reserve = getattr(self._settings, "synthesis_max_output_tokens", 5_000)
        elif "writer" in stage:
            output_reserve = getattr(self._settings, "writer_max_output_tokens", 12_000)
        elif stage in {"report_editor", "global_editor"}:
            output_reserve = getattr(self._settings, "fast_editor_max_output_tokens", 6_000)
        elif stage in {"answerer", "conversation_answer"}:
            output_reserve = getattr(self._settings, "fast_answer_max_output_tokens", 3_000)
        elif stage == "adaptive_research_agent":
            output_reserve = getattr(
                self._settings, "incremental_planner_max_output_tokens", 5_000
            )
        context_window = getattr(self._settings, "context_window_tokens", 64_000)
        safety_margin = getattr(self._settings, "context_safety_margin_tokens", 2_048)
        return ContextBudget(
            context_window_tokens=context_window,
            output_reserve_tokens=min(output_reserve, max(1, context_window // 4)),
            safety_margin_tokens=min(safety_margin, max(1, context_window // 8)),
        ).max_input_tokens

    async def _record_context_budget(
        self,
        run_id: uuid.UUID,
        stage: str,
        agent_input: str | list[dict],
        *,
        trimmed_sections: tuple[str, ...] = (),
        omitted_sections: tuple[str, ...] = (),
    ) -> None:
        maximum = self._input_budget_for_stage(stage)
        estimated = ensure_input_budget(
            agent_input,
            max_input_tokens=maximum,
            stage=stage,
        )
        if hasattr(self._repository, "record_event"):
            await self._repository.record_event(
                run_id,
                "context_budget_checked",
                f"{stage} input fitted within its request-level context budget",
                data={
                    "stage": stage,
                    "estimated_input_tokens": estimated,
                    "max_input_tokens": maximum,
                    "trimmed_sections": list(trimmed_sections),
                    "omitted_sections": list(omitted_sections),
                },
            )

    async def _assess_research(
        self,
        run_id: uuid.UUID,
        request: str,
        plan: ResearchPlan,
        evidence: list[EvidenceView],
        *,
        iteration: int,
        min_sources: int,
        research_queries: list[SearchQuery] | None = None,
    ) -> tuple[ResearchAssessment, EvidenceCoverageMatrix]:
        await self._repository.set_phase(
            run_id,
            "coverage_assessing",
            message=f"Research iteration {iteration}: checking coverage without another model call",
            data={"iteration": iteration},
        )
        contradictions = [
            item.render() for item in detect_contradiction_candidates(evidence, limit=4)
        ]
        matrix = await build_evidence_coverage_matrix(
            plan,
            evidence,
            min_sources=min_sources,
            research_queries=research_queries,
            retriever=getattr(self, "_retriever", None),
            contradictions=contradictions,
            lexical_threshold=self._settings.coverage_lexical_threshold,
            semantic_threshold=self._settings.coverage_semantic_threshold,
            strong_source_threshold=self._settings.coverage_strong_source_threshold,
        )
        gap_items = [item for item in matrix.questions if item.status != "sufficient"]
        if not gap_items and matrix.total_source_count < min_sources:
            gap_items = matrix.questions[:2]
        follow_up_queries = [
            SearchQuery(
                query=item.question[:300],
                purpose=f"Fill {item.status} evidence for research question {item.question_number}",
                language="Chinese" if _contains_cjk(item.question) else "English",
                preferred_source_types=["paper", "official documentation", "primary source"],
                question_numbers=[item.question_number],
                freshness="year" if _freshness_sensitive(request) else "none",
            )
            for item in gap_items
        ][: self._settings.max_search_queries]
        await self._repository.record_event(
            run_id,
            "coverage_assessed",
            "Evidence coverage matrix calculated",
            data={
                "source_count": matrix.total_source_count,
                "relevant_source_count": matrix.relevant_source_count,
                "minimum_sources": min_sources,
                "coverage_ratio": matrix.coverage_ratio,
                "questions": [item.model_dump(mode="json") for item in matrix.questions],
                "contradiction_candidates": contradictions,
            },
        )
        assessment = ResearchAssessment(
            sufficient=matrix.sufficient,
            coverage_summary=(
                f"{matrix.covered_question_count}/{len(matrix.questions)} research questions "
                f"have sufficient evidence across {matrix.total_source_count} sources."
            ),
            gaps=(
                [item.question for item in gap_items]
                or (["Insufficient source diversity"] if not matrix.sufficient else [])
            ),
            contradictions=contradictions,
            follow_up_queries=[] if matrix.sufficient else follow_up_queries,
        )
        return assessment, matrix

    async def _synthesize(
        self,
        run_id: uuid.UUID,
        request: str,
        plan: ResearchPlan,
        evidence_context: str,
        references: dict[int, ReferenceContext],
        material_caveats: list[str] | None = None,
    ) -> EvidenceSynthesis:
        await self._repository.set_phase(
            run_id,
            "synthesizing",
            message="Deriving the final argument and outline from saved Evidence",
        )

        def deterministic_fallback() -> EvidenceSynthesis:
            return self._deterministic_evidence_synthesis(
                request,
                plan,
                references,
                material_caveats=material_caveats,
            )

        if hasattr(self._repository, "get_run"):
            current_run = await self._repository.get_run(run_id)
            saved = dict(getattr(current_run, "checkpoint", {}) or {}).get(
                "evidence_synthesis"
            )
            if saved:
                try:
                    synthesis = EvidenceSynthesis.model_validate(saved)
                    _validate_evidence_synthesis_value(synthesis, plan, references)
                    await self._repository.record_event(
                        run_id,
                        "checkpoint_resumed",
                        "Reusing the persisted evidence-led outline",
                    )
                    return synthesis
                except (TypeError, ValueError):
                    pass

        plan_scope = plan.model_dump_json(include={"requirements", "research_questions"})
        synthesis_input = (
            f"Research request:\n{request}\n\n"
            f"Atomic request requirements and research questions:\n"
            f"{plan_scope}\n\n"
            f"Writing brief and explicit structure flag:\n{plan.writing.model_dump_json()}\n\n"
            f"Material disagreement or caveat candidates:\n"
            f"{json.dumps((material_caveats or [])[:5], ensure_ascii=False)}\n\n"
            f"Numbered saved Evidence:\n{evidence_context}\n\n"
            "Infer the central thesis and final evidence-led outline. Do not merely copy tentative "
            "Planner dimensions unless the brief marks the structure explicit."
        )
        try:
            await self._record_context_budget(run_id, "synthesis", synthesis_input)
            result = await run_validated_output(
                create_synthesis_agent(self._settings),
                synthesis_input,
                lambda output: _validate_evidence_synthesis(
                    output,
                    plan,
                    references,
                ),
                stage="synthesis",
                max_structured_output_retries=min(
                    1, self._settings.max_structured_output_retries
                ),
                max_network_retries=self._settings.max_model_network_retries,
                retry_backoff_seconds=self._settings.model_retry_backoff_seconds,
                request_timeout_seconds=self._settings.stage_timeout_seconds,
                trace_include_sensitive_data=bool(
                    getattr(self._settings, "openai_trace_include_sensitive_data", False)
                ),
                on_retry=partial(self._repository.record_retry, run_id),
                max_input_tokens=self._input_budget_for_stage("synthesis"),
            )
            await self._record_validated_usage(run_id, "synthesis", result)
            synthesis = result.value
            if hasattr(self._repository, "save_checkpoint"):
                await self._repository.save_checkpoint(
                    run_id,
                    evidence_synthesis=synthesis.model_dump(mode="json"),
                )
            await self._repository.record_event(
                run_id,
                "evidence_outline_created",
                "Evidence Synthesis Agent produced a validated argument-led outline",
                data={
                    "section_count": len(synthesis.sections),
                    "uncovered_question_numbers": synthesis.uncovered_question_numbers,
                },
            )
            return synthesis
        except Exception as exc:
            await self._repository.record_event(
                run_id,
                "synthesis_degraded",
                "Evidence-led synthesis was unavailable; deterministic outline retained",
                data={"error": f"{type(exc).__name__}: {exc}"[:1500]},
            )
            return deterministic_fallback()

    def _deterministic_evidence_synthesis(
        self,
        request: str,
        plan: ResearchPlan,
        references: dict[int, ReferenceContext],
        *,
        material_caveats: list[str] | None = None,
    ) -> EvidenceSynthesis:
        questions = plan.research_questions or [request]
        planned_headings = (
            plan.writing.structure
            if plan.writing.structure_is_explicit
            else plan.writing.structure[:6]
        )
        headings = planned_headings or questions[:6]
        assignments: list[list[int]] = [[] for _ in headings]
        for question_number, question in enumerate(questions, start=1):
            heading_scores = rank_chunks(question, headings, 1)
            heading_index = (
                heading_scores[0][0] if heading_scores else (question_number - 1) % len(headings)
            )
            assignments[heading_index].append(question_number)

        serial_writing = _requires_serial_writing(request)
        sections: list[EvidenceOutlineSection] = []
        for index, heading in enumerate(headings):
            question_numbers = assignments[index]
            if not question_numbers:
                question_numbers = [min(index + 1, len(questions))]
            mapped_queries = [
                item.query
                for item in plan.queries
                if any(number in item.question_numbers for number in question_numbers)
            ]
            signal = " ".join(
                [heading, *(questions[number - 1] for number in question_numbers), *mapped_queries]
            )
            ranked_references = _select_section_references(
                signal,
                references,
                limit=4,
            )
            sections.append(
                EvidenceOutlineSection(
                    heading=heading,
                    purpose="Use the strongest relevant evidence to answer the mapped questions.",
                    core_claim=f"Resolve the questions assigned to {heading} from saved evidence.",
                    section_role=(
                        "Establish the argument's starting point."
                        if index == 0
                        else "Advance the argument beyond the preceding section."
                    ),
                    depends_on_sections=[index] if index > 0 and serial_writing else [],
                    handoff_to_next=(
                        f"Prepare the reader for {headings[index + 1]}."
                        if index + 1 < len(headings)
                        else "Support the final synthesis."
                    ),
                    avoid_repeating=headings[:index][-2:],
                    source_numbers=ranked_references,
                    question_numbers=question_numbers,
                )
            )
        central_thesis = f"Develop a coherent answer to: {request}"
        return EvidenceSynthesis(
            central_thesis=central_thesis,
            argument_strategy=(
                "Move through dependent evidence in sequence before synthesizing the result."
                if serial_writing
                else "Assign distinct analytical responsibilities, then synthesize their results."
            ),
            writing_mode="serial" if serial_writing else "parallel",
            opening_commitments=[central_thesis],
            conclusion_commitments=[central_thesis],
            sections=sections,
            material_caveats=(material_caveats or [])[:5],
        )

    async def _run_text_agent(
        self,
        run_id: uuid.UUID,
        stage: str,
        agent: object,
        agent_input: str | list[dict],
        *,
        max_turns: int = 2,
        max_network_retries: int | None = None,
        trimmed_sections: tuple[str, ...] = (),
        omitted_sections: tuple[str, ...] = (),
    ) -> object:
        await self._record_context_budget(
            run_id,
            stage,
            agent_input,
            trimmed_sections=trimmed_sections,
            omitted_sections=omitted_sections,
        )
        attempt = 0
        retry_limit = (
            self._settings.max_model_network_retries
            if max_network_retries is None
            else max_network_retries
        )
        while True:
            try:
                async with asyncio.timeout(self._settings.stage_timeout_seconds):
                    result = await Runner.run(
                        agent,
                        agent_input,
                        max_turns=max_turns,
                        run_config=RunConfig(
                            trace_include_sensitive_data=bool(
                                getattr(
                                    self._settings,
                                    "openai_trace_include_sensitive_data",
                                    False,
                                )
                            )
                        ),
                    )
                usage = result.context_wrapper.usage
                await self._repository.record_model_usage(
                    run_id,
                    stage,
                    requests=usage.requests,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    total_tokens=usage.total_tokens,
                )
                return result
            except Exception as exc:
                retryable = is_transient_model_error(exc) or isinstance(exc, TimeoutError)
                if not retryable or attempt >= retry_limit:
                    raise
                attempt += 1
                await self._repository.record_retry(run_id, "network", stage, attempt, exc)
                await asyncio.sleep(
                    self._settings.model_retry_backoff_seconds * (2 ** (attempt - 1))
                )

    async def _write(
        self,
        run_id: uuid.UUID,
        request: str,
        evidence: list[EvidenceView],
        *,
        answer_mode: bool = False,
        writing_plan: ResearchPlan | None = None,
        conversation_context: str = "",
        max_evidence_chunks: int = 24,
        max_chunks_per_source: int = 3,
        base_report: str | None = None,
        preferred_reference_numbers: dict[str, int] | None = None,
        fast_model: bool = False,
        evidence_coverage: float = 1.0,
        section_writing: bool = False,
        material_caveats: list[str] | None = None,
    ) -> WrittenText:
        plan = writing_plan or _fallback_research_plan(request)
        stage = "answerer" if answer_mode else "writer"
        fixed_context = "\n".join(
            [
                request,
                conversation_context,
                plan.writing.model_dump_json(),
                _strip_bibliography(base_report) if base_report else "",
            ]
        )
        evidence_token_budget = min(
            getattr(self._settings, "max_evidence_context_tokens", 24_000),
            max(
                1_000,
                self._input_budget_for_stage(stage)
                - estimate_tokens(fixed_context)
                - 4_000,
            ),
        )
        context, references = _render_evidence_context(
            evidence,
            max_chunks=max_evidence_chunks,
            max_chunks_per_source=max_chunks_per_source,
            preferred_reference_numbers=preferred_reference_numbers,
            max_tokens=evidence_token_budget,
        )
        if answer_mode:
            synthesis = None
        elif base_report:
            synthesis = self._deterministic_evidence_synthesis(
                request,
                plan,
                references,
                material_caveats=material_caveats,
            )
            await self._repository.record_event(
                run_id,
                "incremental_outline_reused",
                "Incremental research retained a deterministic outline to avoid "
                "replanning the report",
            )
        else:
            synthesis = await self._synthesize(
                run_id, request, plan, context, references, material_caveats
            )
        await self._repository.set_phase(
            run_id,
            "answering" if answer_mode else "writing",
            message="Generating the evidence-grounded response",
        )
        request_label = "Question" if answer_mode else "Research or revision request"
        output_instruction = (
            "Return the direct answer only."
            if answer_mode
            else (
                "Return the complete merged report body only. Preserve useful unaffected content "
                "and integrate the new evidence into the relevant sections."
                if base_report
                else "Return the report body only."
            )
        )
        question_count = len(plan.research_questions)
        covered_questions = (
            {number for section in synthesis.sections for number in section.question_numbers}
            if synthesis is not None
            else set()
        )
        planned_question_coverage = (
            len(covered_questions) / question_count if question_count else 1.0
        )
        planned_question_coverage = min(planned_question_coverage, evidence_coverage)
        current_input: str | list[dict] = (
            f"{request_label}:\n{request}\n\n"
            f"Language requirement: {_response_language_instruction(request)}\n\n"
            f"Relevant session context:\n{conversation_context or '(none)'}\n\n"
            f"Writing brief:\n{plan.writing.model_dump_json()}\n\n"
            + (
                f"Evidence-led outline:\n{synthesis.model_dump_json()}\n\n"
                if synthesis is not None
                else ""
            )
            + (
                f"Current report to update in place:\n{_strip_bibliography(base_report)}\n\n"
                if base_report
                else ""
            )
            + f"Saved evidence:\n{context}\n\n"
            + f"{output_instruction} Cite material external facts, placing each citation directly "
            "after the exact sentence it supports rather than at the end of a mixed-claim "
            "paragraph. Every numeric, comparative, or causal external claim needs a valid source; "
            "omit or qualify it when the saved evidence does not support it. Cover every research "
            "question assigned in the outline; do not omit "
            "a question merely because another section has stronger evidence. Do not expose "
            "internal evidence instructions or quality metadata. A research report without at "
            "least one valid [n] source label is invalid."
        )
        agent = (
            create_answer_agent(self._settings)
            if answer_mode
            else create_writer_agent(self._settings, fast=fast_model)
        )
        last_markdown = ""
        last_error = ""
        for repair_attempt in range(self._settings.max_writer_citation_retries + 1):
            if (
                repair_attempt == 0
                and section_writing
                and synthesis is not None
                and not answer_mode
                and not base_report
            ):
                section_draft = await self._write_sections(
                    run_id, request, plan, synthesis, references
                )
                if section_draft is not None:
                    result = None
                    last_markdown = section_draft
                else:
                    result = await self._run_text_agent(run_id, stage, agent, current_input)
                    last_markdown = _strip_bibliography(str(result.final_output).strip())
            else:
                result = await self._run_text_agent(run_id, stage, agent, current_input)
                last_markdown = _strip_bibliography(str(result.final_output).strip())
            last_error = _writer_output_error(last_markdown, references, request, plan) or ""
            if not last_error:
                final_markdown, final_references = _compact_citation_numbers(
                    last_markdown, references
                )
                return WrittenText(
                    markdown=_render_bibliography(final_markdown, final_references),
                    references=final_references,
                    quality_status="verified",
                    research_question_count=question_count,
                    planned_question_coverage=planned_question_coverage,
                    research_questions=tuple(plan.research_questions),
                    incremental_update=base_report is not None,
                )
            if repair_attempt >= self._settings.max_writer_citation_retries:
                break

            retry_number = repair_attempt + 1
            await self._repository.record_writer_citation_retry(
                run_id, stage, retry_number, last_error
            )
            current_input = (
                result.to_input_list()
                if result is not None
                else [{"role": "assistant", "content": last_markdown}]
            )
            available = ", ".join(f"[{number}]" for number in references)
            repair_scope = (
                "Correct only the listed high-risk uncited claims. Add a citation only when the "
                "saved evidence directly supports that claim, and place it immediately after the "
                "supported sentence; otherwise remove or soften the "
                "unsupported detail. Do not add citations to unrelated recommendations or prose. "
                if last_error.startswith("high-risk factual claims lack citations")
                else "Add valid citations to material external claims. "
            )
            current_input.append(
                {
                    "role": "user",
                    "content": (
                        "Your previous response failed citation validation. Return the complete "
                        "corrected response, not a patch. Preserve the user's requested language "
                        f"and format. {repair_scope}Avoid "
                        "turning the response into source-by-source notes or disclaimers. No other "
                        "numeric source labels are allowed.\n\n"
                        f"Validation error: {last_error}\n"
                        f"Available source labels: {available}"
                    ),
                }
            )

        warning = (
            "引用修复已达到上限；以下内容是未验证草稿，不能视为 Evidence 已验证结论。"
            f" 原因：{last_error}"
        )
        draft = f"> **【未验证草稿】**\n> {warning}\n\n{last_markdown}"
        final_draft, final_references = _compact_citation_numbers(draft, references)
        return WrittenText(
            markdown=_render_bibliography(final_draft, final_references),
            references=final_references,
            quality_status="needs_revision",
            quality_warning=warning,
            research_question_count=question_count,
            planned_question_coverage=planned_question_coverage,
            research_questions=tuple(plan.research_questions),
            incremental_update=base_report is not None,
        )

    async def _write_sections(
        self,
        run_id: uuid.UUID,
        request: str,
        plan: ResearchPlan,
        synthesis: EvidenceSynthesis,
        references: dict[int, ReferenceContext],
    ) -> str | None:
        if synthesis.writing_mode == "serial":
            await self._repository.record_event(
                run_id,
                "section_writing_skipped",
                "The synthesis blueprint requires serial reasoning; using one Writer",
                data={"writing_mode": synthesis.writing_mode},
            )
            return None
        if len(synthesis.sections) > 6:
            await self._repository.record_event(
                run_id,
                "section_writing_skipped",
                "The validated outline exceeds the parallel-section limit; using one Writer",
                data={"section_count": len(synthesis.sections), "parallel_limit": 6},
            )
            return None
        sections = synthesis.sections
        if len(sections) < 2:
            return None
        await self._repository.set_phase(
            run_id,
            "section_writing",
            message=f"Writing {len(sections)} evidence-mapped sections in parallel",
        )
        semaphore = asyncio.Semaphore(3)
        argument_blueprint = _render_argument_blueprint(synthesis)

        async def write_one(index: int, section: EvidenceOutlineSection) -> str:
            selected_numbers = [
                number for number in section.source_numbers if number in references
            ]
            section_context = _render_reference_subset(references, selected_numbers)
            async with semaphore:
                result = await self._run_text_agent(
                    run_id,
                    f"section_writer_{index}",
                    create_writer_agent(self._settings),
                    (
                        f"Full research request:\n{request}\n\n"
                        f"Language requirement: {_response_language_instruction(request)}\n\n"
                        f"Writing brief:\n{plan.writing.model_dump_json()}\n\n"
                        f"Shared global argument blueprint:\n{argument_blueprint}\n\n"
                        f"Write only this report section:\n{section.model_dump_json()}\n\n"
                        f"Material disagreement candidates to handle only when relevant:\n"
                        f"{json.dumps(synthesis.material_caveats, ensure_ascii=False)}\n\n"
                        f"Evidence available for this section:\n{section_context}\n\n"
                        "Return a Markdown section beginning with its heading. Respect what prior "
                        "sections establish, advance this section's owned core claim, hand off to "
                        "the next section, and do not repeat content assigned elsewhere. Answer "
                        "every mapped research question, synthesize sources, and keep exact [n] "
                        "labels."
                    ),
                )
                return _strip_bibliography(str(result.final_output).strip())

        results = await asyncio.gather(
            *(write_one(index, section) for index, section in enumerate(sections, start=1)),
            return_exceptions=True,
        )
        if any(isinstance(item, BaseException) or not str(item).strip() for item in results):
            await self._repository.record_event(
                run_id,
                "section_writing_degraded",
                "A section failed; falling back to the single-pass writer",
            )
            return None
        assembled = "\n\n".join(str(item).strip() for item in results)
        try:
            await self._repository.set_phase(
                run_id,
                "global_editing",
                message="Running one bounded global coherence edit",
            )
            edited = await self._run_text_agent(
                run_id,
                "global_editor",
                create_global_editor_agent(self._settings),
                (
                    f"Language requirement: {_response_language_instruction(request)}\n\n"
                    f"Research request:\n{request}\n\n"
                    f"Writing brief:\n{plan.writing.model_dump_json()}\n\n"
                    f"Global argument blueprint:\n{argument_blueprint}\n\n"
                    f"Draft assembled from independently written sections:\n{assembled}\n\n"
                    "Perform one bounded integration pass: generate or revise the opening, "
                    "transitions, and conclusion; remove repetition; reconcile terminology and "
                    "logical order. Preserve required sections, material claims, research-question "
                    "answers, all existing citation labels, numbers, and URLs. Add no external "
                    "fact. Return the complete report body only."
                ),
            )
            candidate = _strip_bibliography(str(edited.final_output).strip())
            validation_error = _global_edit_error(
                candidate,
                assembled,
                synthesis,
                references,
                plan,
            )
            if validation_error is None:
                return candidate
            await self._repository.record_event(
                run_id,
                "global_editing_rejected",
                "The bounded global edit failed deterministic integrity checks",
                data={"error": validation_error},
            )
        except Exception as exc:
            await self._repository.record_event(
                run_id,
                "global_editing_degraded",
                "Global edit unavailable; preserving the complete section draft",
                data={"error": f"{type(exc).__name__}: {exc}"[:1000]},
            )
        return assembled

    async def _soft_grounding_repair(
        self,
        run_id: uuid.UUID,
        request: str,
        written: WrittenText,
        audit: ReportAudit,
        plan: ResearchPlan,
    ) -> WrittenText:
        """Screen a few risky claims and allow at most one fail-open correction pass."""
        if (
            written.quality_status != "verified"
            or getattr(self._settings, "max_writer_grounding_retries", 0) <= 0
        ):
            return written
        targets = _select_risky_grounding_pairs(audit)[:8]
        if not targets:
            return written

        expected_pairs = [
            (claim.ordinal, check.source_number) for claim, check in targets
        ]
        blocks = []
        for claim, check in targets:
            reference = written.references.get(check.source_number)
            if reference is None:
                continue
            source_excerpt = "\n---\n".join(reference.snippets)[:2400]
            blocks.append(
                f"CLAIM {claim.ordinal} / SOURCE {check.source_number}\n"
                f"Claim: {claim.text}\n"
                f"Source title: {reference.title}\n"
                f"Source excerpt:\n{render_untrusted_source_data(source_excerpt)}"
            )
        if not blocks:
            return written

        try:
            verifier_input = (
                "Check only the following high-risk claim-source pairs. Return one JSON "
                "result for every pair and no prose outside JSON.\n\n" + "\n\n".join(blocks)
            )
            await self._record_context_budget(
                run_id, "risk_citation_verifier", verifier_input
            )
            result = await run_validated_output(
                create_citation_verifier_agent(self._settings),
                verifier_input,
                lambda output: validate_citation_checks(output, expected_pairs),
                stage="risk_citation_verifier",
                max_structured_output_retries=0,
                max_network_retries=0,
                retry_backoff_seconds=self._settings.model_retry_backoff_seconds,
                request_timeout_seconds=min(35.0, self._settings.stage_timeout_seconds),
                trace_include_sensitive_data=bool(
                    getattr(self._settings, "openai_trace_include_sensitive_data", False)
                ),
                max_input_tokens=self._input_budget_for_stage(
                    "risk_citation_verifier"
                ),
            )
            await self._record_validated_usage(run_id, "risk_citation_verifier", result)
        except Exception as exc:
            await self._repository.record_event(
                run_id,
                "citation_verification_degraded",
                "Risk-based citation verification was skipped without blocking the report",
                data={"error": f"{type(exc).__name__}: {exc}"[:1000]},
            )
            return written

        unsupported = [
            item
            for item in result.value.checks
            if item.verdict == "unsupported" and item.confidence >= 0.7
        ]
        await self._repository.record_event(
            run_id,
            "risk_citation_screened",
            "A bounded set of high-risk citations was screened",
            data={
                "pair_count": len(result.value.checks),
                "high_confidence_unsupported": len(unsupported),
            },
        )
        if not unsupported:
            return written

        source_numbers = sorted({item.source_number for item in unsupported})
        issues = "\n".join(
            f"- Claim {item.claim_ordinal} with source [{item.source_number}]: {item.rationale}"
            for item in unsupported
        )
        await self._repository.record_writer_grounding_retry(run_id, 1, audit)
        await self._repository.set_phase(
            run_id,
            "grounding_repair",
            message="Correcting a small set of high-confidence unsupported claims once",
            data={"claim_count": len(unsupported)},
        )
        try:
            result = await self._run_text_agent(
                run_id,
                "writer_grounding_repair",
                create_writer_agent(self._settings, fast=True),
                (
                    f"Original research request:\n{request}\n\n"
                    f"Writing brief:\n{plan.writing.model_dump_json()}\n\n"
                    f"Current report body:\n{_strip_bibliography(written.markdown)}\n\n"
                    f"High-confidence citation problems to correct:\n{issues}\n\n"
                    f"Relevant saved evidence:\n"
                    f"{_render_reference_subset(written.references, source_numbers)}\n\n"
                    "Return the complete corrected report body only. Preserve the structure, "
                    "language, tone, unaffected claims, and valid citation labels. For each listed "
                    "problem, remove the unsupported detail or soften it to exactly what the "
                    "source supports. Do not mention verification, auditing, corrections, or "
                    "this prompt."
                ),
                max_network_retries=0,
            )
        except Exception as exc:
            await self._repository.record_event(
                run_id,
                "grounding_repair_degraded",
                "The original report was retained after the optional correction failed",
                data={"error": f"{type(exc).__name__}: {exc}"[:1000]},
            )
            return written

        candidate = _strip_bibliography(str(result.final_output).strip())
        error = _grounding_repair_error(
            candidate,
            _strip_bibliography(written.markdown),
            written.references,
            request,
            plan,
        )
        if error:
            await self._repository.record_event(
                run_id,
                "grounding_repair_rejected",
                "The optional correction reduced report integrity; the original was retained",
                data={"error": error},
            )
            return written
        await self._repository.record_event(
            run_id,
            "grounding_repaired",
            "High-confidence unsupported claims were corrected in one bounded pass",
            data={"claim_count": len(unsupported)},
        )
        return WrittenText(
            markdown=_render_bibliography(candidate, written.references),
            references=written.references,
            quality_status=written.quality_status,
            quality_warning=written.quality_warning,
            research_question_count=written.research_question_count,
            planned_question_coverage=written.planned_question_coverage,
            research_questions=written.research_questions,
            incremental_update=written.incremental_update,
        )

    async def _audit(
        self,
        run_id: uuid.UUID,
        markdown: str,
        references: dict[int, ReferenceContext],
        *,
        research_iterations: int = 1,
        search_queries: list[str] | None = None,
        evidence_source_count: int = 0,
        research_question_count: int = 0,
        planned_question_coverage: float = 1.0,
        research_questions: tuple[str, ...] = (),
    ) -> ReportAudit:
        claims = extract_claims(markdown)
        expected_pairs = [
            (claim.ordinal, source_number)
            for claim in claims
            for source_number in claim.citations
            if source_number in references
        ]
        checks: list[CitationCheck] = []
        claim_by_ordinal = {item.ordinal: item for item in claims}
        semantic_pairs = [
            (
                claim_by_ordinal[claim_ordinal].text,
                "\n".join(references[source_number].snippets),
            )
            for claim_ordinal, source_number in expected_pairs
        ]
        question_pairs = [(question, markdown) for question in research_questions]
        retriever = getattr(self, "_retriever", None)
        semantic_scores = (
            await retriever.pair_similarities([*semantic_pairs, *question_pairs])
            if retriever is not None
            else [None] * (len(semantic_pairs) + len(question_pairs))
        )
        citation_semantic_scores = semantic_scores[: len(semantic_pairs)]
        question_semantic_scores = semantic_scores[len(semantic_pairs) :]
        for pair_index, (claim_ordinal, source_number) in enumerate(expected_pairs):
            checks.append(
                _quick_citation_check(
                    claim_by_ordinal[claim_ordinal],
                    references[source_number],
                    semantic_score=citation_semantic_scores[pair_index],
                )
            )

        cited_numbers = sorted(
            {number for claim in claims for number in claim.citations if number in references}
        )
        assessments: list[SourceAssessmentResult] = []
        for number in cited_numbers:
            reference = references[number]
            quality = assess_source_quality(reference.url, reference.title)
            assessments.append(
                SourceAssessmentResult(
                    source_number=number,
                    source_id=reference.source_id,
                    title=reference.title,
                    url=reference.url,
                    category=quality.category,
                    quality_score=quality.score,
                    is_primary=quality.is_primary,
                    reasons=list(quality.reasons),
                )
            )

        claim_count = len(claims)
        cited_claim_count = sum(bool(item.citations) for item in claims)
        supported_count = sum(item.verdict == "supported" for item in checks)
        cited_claims = [item for item in claims if item.citations]
        checks_by_claim: defaultdict[int, list[CitationCheck]] = defaultdict(list)
        for item in checks:
            checks_by_claim[item.claim_ordinal].append(item)
        supported_claim_count = 0
        for claim in cited_claims:
            claim_checks = checks_by_claim[claim.ordinal]
            supported = sum(item.verdict == "supported" for item in claim_checks)
            partial_count = sum(item.verdict == "partially_supported" for item in claim_checks)
            unsupported = sum(item.verdict == "unsupported" for item in claim_checks)
            if supported or (partial_count >= 2 and unsupported == 0):
                supported_claim_count += 1
        paragraph_count, bullet_ratio, citation_density, disclaimer_count = writing_quality_metrics(
            markdown
        )
        queries = search_queries or []
        report_body = markdown.split("## 参考文献", 1)[0]
        covered_report_questions = sum(
            rank_chunks(question, [report_body], 1)[0][2] >= 0.12
            or (
                question_semantic_scores[index] is not None
                and question_semantic_scores[index] >= 0.38
            )
            for index, question in enumerate(research_questions)
        )
        metrics = AuditMetrics(
            claim_count=claim_count,
            cited_claim_count=cited_claim_count,
            citation_pair_count=len(checks),
            supported_citation_count=supported_count,
            supported_claim_count=supported_claim_count,
            cited_source_count=len(assessments),
            citation_recall=cited_claim_count / claim_count if claim_count else 1.0,
            citation_support_rate=(
                supported_claim_count / len(cited_claims) if cited_claims else 0.0
            ),
            citation_pair_support_rate=supported_count / len(checks) if checks else 0.0,
            source_quality_average=(
                sum(item.quality_score for item in assessments) / len(assessments)
                if assessments
                else 0.0
            ),
            primary_source_ratio=(
                sum(item.is_primary for item in assessments) / len(assessments)
                if assessments
                else 0.0
            ),
            report_body_characters=report_body_character_count(markdown),
            paragraph_count=paragraph_count,
            bullet_line_ratio=bullet_ratio,
            citation_density_per_1000_chars=citation_density,
            disclaimer_phrase_count=disclaimer_count,
            research_iterations=research_iterations,
            search_query_count=len(queries),
            english_search_query_count=sum(_looks_english_query(item) for item in queries),
            evidence_source_count=evidence_source_count or len(references),
            research_question_count=research_question_count,
            planned_question_coverage=planned_question_coverage,
            report_question_coverage=(
                covered_report_questions / len(research_questions) if research_questions else 1.0
            ),
        )
        return ReportAudit(
            claims=claims,
            citation_checks=checks,
            sources=assessments,
            metrics=metrics,
            verification_status="completed",
            verification_method="heuristic",
            warnings=[
                "Fast deterministic citation screening was used; semantic LLM "
                "verification was not run."
            ],
        )

    def _artifact_directory(self, conversation_id: uuid.UUID) -> Path:
        directory = self._settings.artifacts_dir / str(conversation_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    @staticmethod
    def _select_evidence(
        query: str, evidence: list[EvidenceView], limit: int = 24
    ) -> list[EvidenceView]:
        ranked = rank_chunks(query, [item.content for item in evidence], len(evidence))
        selected: list[EvidenceView] = []
        per_source: defaultdict[uuid.UUID, int] = defaultdict(int)
        seen: set[tuple[uuid.UUID, str]] = set()
        for ordinal, _content, _score in ranked:
            item = evidence[ordinal]
            signature = (item.source_id, item.content.strip())
            if signature in seen or per_source[item.source_id] >= 3:
                continue
            seen.add(signature)
            per_source[item.source_id] += 1
            selected.append(item)
            if len(selected) >= limit:
                break
        return selected

    def _write_report_artifact(
        self, conversation_id: uuid.UUID, version: int, markdown: str
    ) -> Path:
        path = self._artifact_directory(conversation_id) / f"report-v{version}.md"
        path.write_text(markdown, encoding="utf-8")
        return path

    def _write_audit_artifact(
        self, conversation_id: uuid.UUID, version: int, audit: ReportAudit
    ) -> Path:
        path = self._artifact_directory(conversation_id) / f"report-v{version}.audit.json"
        path.write_text(audit.model_dump_json(indent=2), encoding="utf-8")
        return path


def _prioritize_evidence_for_writing(
    evidence: list[EvidenceView], plan: ResearchPlan
) -> list[EvidenceView]:
    brief = " ".join(
        (
            plan.writing.audience,
            plan.writing.purpose,
            plan.writing.deliverable,
            plan.writing.tone,
        )
    ).lower()
    academic = any(
        marker in brief for marker in ("academic", "paper", "introduction", "论文", "学术")
    )
    if not academic:
        return evidence
    by_source: dict[uuid.UUID, list[EvidenceView]] = defaultdict(list)
    for item in evidence:
        by_source[item.source_id].append(item)
    groups = sorted(
        by_source.values(),
        key=lambda items: (
            assess_source_quality(items[0].url, items[0].title).score,
            max(item.relevance_score for item in items),
        ),
        reverse=True,
    )
    selected_groups = [
        items
        for items in groups
        if assess_source_quality(items[0].url, items[0].title).score >= 0.8
    ]
    if len(selected_groups) < 4:
        selected_ids = {items[0].source_id for items in selected_groups}
        supplemental = [items for items in groups if items[0].source_id not in selected_ids]
        selected_groups.extend(supplemental[: 4 - len(selected_groups)])
    selected: list[EvidenceView] = []
    for items in selected_groups[:8]:
        selected.extend(items[:3])
    return selected[:24] or evidence


def _select_section_references(
    signal: str,
    references: dict[int, ReferenceContext],
    *,
    limit: int,
) -> list[int]:
    """Select a relevant, source-aware portfolio without prescribing the prose."""
    if not references or limit <= 0:
        return []
    numbers = list(references)
    documents = [
        references[number].title + " " + " ".join(references[number].snippets)
        for number in numbers
    ]
    lexical = {
        numbers[ordinal]: score
        for ordinal, _content, score in rank_chunks(signal, documents, len(documents))
    }

    def quality(number: int):
        reference = references[number]
        return assess_source_quality(reference.url, reference.title)

    ranked = sorted(
        numbers,
        key=lambda number: (
            0.72 * lexical.get(number, 0.0) + 0.28 * quality(number).score,
            quality(number).is_primary,
        ),
        reverse=True,
    )
    best_relevance = max(lexical.values(), default=0.0)
    relevance_floor = max(0.025, best_relevance * 0.3)
    selected: list[int] = []

    # Keep a relevant paper when one is already available; secondary articles remain eligible.
    research_sources = [
        number
        for number in ranked
        if quality(number).category
        in {"research_preprint", "scholarly_publication", "academic_institution"}
        and lexical.get(number, 0.0) >= relevance_floor
    ]
    if research_sources:
        selected.append(research_sources[0])

    category_counts: defaultdict[str, int] = defaultdict(int)
    for number in selected:
        category_counts[quality(number).category] += 1
    for number in ranked:
        if number in selected:
            continue
        category = quality(number).category
        if category_counts[category] >= 2:
            continue
        selected.append(number)
        category_counts[category] += 1
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        selected.extend(number for number in ranked if number not in selected)
    return selected[:limit]


def _select_research_anchors(
    request: str,
    research_questions: list[str],
    evidence: list[EvidenceView],
    *,
    limit: int,
    research_queries: list[SearchQuery] | None = None,
) -> list[EvidenceView]:
    if not evidence:
        return []
    selected: list[EvidenceView] = []
    seen: set[tuple[uuid.UUID, str]] = set()
    per_source: defaultdict[uuid.UUID, int] = defaultdict(int)

    def add_ranked(
        signals: list[str],
        candidate_limit: int,
        mapped_query_texts: set[str] | None = None,
    ) -> None:
        mapped_query_texts = mapped_query_texts or set()
        lexical_scores = {
            ordinal: max(
                rank_chunks(signal, [item.content], 1)[0][2] for signal in signals
            )
            for ordinal, item in enumerate(evidence)
        }
        ranked_ordinals = sorted(
            range(len(evidence)),
            key=lambda ordinal: (
                0.5 * lexical_scores.get(ordinal, 0.0)
                + 0.2 * min(1.0, evidence[ordinal].relevance_score)
                + 0.3
                * assess_source_quality(evidence[ordinal].url, evidence[ordinal].title).score
                + (0.35 if evidence[ordinal].query in mapped_query_texts else 0.0)
            ),
            reverse=True,
        )[:candidate_limit]
        for ordinal in ranked_ordinals:
            item = evidence[ordinal]
            signature = (item.source_id, item.content.strip())
            if signature in seen or per_source[item.source_id] >= 4:
                continue
            seen.add(signature)
            per_source[item.source_id] += 1
            selected.append(item)
            if len(selected) >= limit:
                return

    per_question = max(2, min(5, limit // max(1, len(research_questions) + 1)))
    for question_number, question in enumerate(research_questions, start=1):
        mapped_queries = {
            item.query
            for item in research_queries or []
            if question_number in item.question_numbers
        }
        add_ranked([question, *mapped_queries], per_question, mapped_queries)
        if len(selected) >= limit:
            return selected
    add_ranked([request], len(evidence))
    return selected[:limit]


def _include_report_reference_anchors(
    selected: list[EvidenceView],
    all_evidence: list[EvidenceView],
    reference_urls: set[str],
    *,
    limit: int,
) -> list[EvidenceView]:
    if not reference_urls:
        return selected[:limit]
    by_url: defaultdict[str, list[EvidenceView]] = defaultdict(list)
    for item in all_evidence:
        if item.url in reference_urls:
            by_url[item.url].append(item)
    required = [
        max(items, key=lambda item: item.relevance_score)
        for url, items in by_url.items()
        if url in reference_urls
    ]
    combined: list[EvidenceView] = []
    seen: set[tuple[uuid.UUID, str]] = set()
    for item in [*required, *selected]:
        signature = (item.source_id, item.content.strip())
        if signature in seen:
            continue
        seen.add(signature)
        combined.append(item)
        if len(combined) >= limit:
            break
    return combined


def _select_report_context(markdown: str, query: str, *, token_budget: int) -> str:
    body = _strip_bibliography(markdown)
    if estimate_tokens(body) <= token_budget:
        return body
    sections = [
        item.strip()
        for item in re.split(r"(?m)(?=^#{1,4}\s+)", body)
        if item.strip()
    ]
    if not sections:
        return body[: max(500, int(len(body) * token_budget / max(1, estimate_tokens(body))))]
    ranking = rank_chunks(query, sections, len(sections))
    selected: set[int] = set()
    used = 0
    for ordinal, _text, _score in ranking:
        cost = estimate_tokens(sections[ordinal])
        if selected and used + cost > token_budget:
            continue
        selected.add(ordinal)
        used += cost
        if used >= token_budget:
            break
    if not selected:
        selected.add(ranking[0][0] if ranking else 0)
    rendered = "\n\n".join(sections[index] for index in sorted(selected))
    if estimate_tokens(rendered) > token_budget:
        ratio = token_budget / max(1, estimate_tokens(rendered))
        rendered = rendered[: max(500, int(len(rendered) * ratio))].rstrip()
    return rendered + "\n\n[Only report sections relevant to this answer were loaded.]"


def _render_evidence_context(
    evidence: list[EvidenceView],
    max_chunks: int = 24,
    max_chunks_per_source: int = 3,
    *,
    preferred_reference_numbers: dict[str, int] | None = None,
    max_tokens: int | None = None,
) -> tuple[str, dict[int, ReferenceContext]]:
    by_source: dict[uuid.UUID, list[EvidenceView]] = defaultdict(list)
    for item in evidence:
        by_source[item.source_id].append(item)

    references: dict[int, ReferenceContext] = {}
    blocks: list[str] = []
    chunk_count = 0
    context_token_count = 0
    preferred_reference_numbers = preferred_reference_numbers or {}
    source_groups = sorted(
        by_source.values(),
        key=lambda items: (
            items[0].url in preferred_reference_numbers,
            assess_source_quality(items[0].url, items[0].title).is_primary,
            0.45 * max(item.relevance_score for item in items)
            + 0.55 * assess_source_quality(items[0].url, items[0].title).score,
        ),
        reverse=True,
    )
    used_numbers: set[int] = set()
    next_number = max(preferred_reference_numbers.values(), default=0) + 1
    numbered_groups: list[tuple[int, list[EvidenceView]]] = []
    for items in source_groups:
        number = preferred_reference_numbers.get(items[0].url)
        if number is None or number in used_numbers:
            while next_number in used_numbers:
                next_number += 1
            number = next_number
            next_number += 1
        used_numbers.add(number)
        numbered_groups.append((number, items))
    for number, items in numbered_groups:
        first = items[0]
        quality = assess_source_quality(first.url, first.title)
        source_chunk_limit = (
            1 if first.url in preferred_reference_numbers else max_chunks_per_source
        )
        snippets: list[str] = []
        seen: set[str] = set()
        for item in items:
            normalized = item.content.strip()
            if normalized in seen:
                continue
            seen.add(normalized)
            snippets.append(normalized)
            chunk_count += 1
            if chunk_count >= max_chunks or len(snippets) >= source_chunk_limit:
                break
        candidate_reference = ReferenceContext(
            number=number,
            source_id=first.source_id,
            title=first.title,
            url=first.url,
            fetched_at=first.fetched_at,
            snippets=tuple(snippets),
        )
        candidate_block = (
            f"SOURCE [{number}]\nAuthority category: {quality.category}\n"
            + render_untrusted_source_data(
                f"Title: {first.title}\nURL: {first.url}\n"
                f"Retrieved for: {first.query or 'session research'}\n"
                + "\n---\n".join(snippets)
            )
        )
        block_tokens = estimate_tokens(candidate_block)
        if max_tokens is not None and context_token_count + block_tokens > max_tokens:
            required_existing_source = first.url in preferred_reference_numbers
            if required_existing_source:
                pass
            elif blocks:
                break
            else:
                available = max(200, max_tokens - estimate_tokens(candidate_block[:500]))
                shortened = snippets[0] if snippets else ""
                while shortened and estimate_tokens(shortened) > available:
                    shortened = shortened[: max(80, int(len(shortened) * 0.75))]
                candidate_reference = ReferenceContext(
                    number=number,
                    source_id=first.source_id,
                    title=first.title,
                    url=first.url,
                    fetched_at=first.fetched_at,
                    snippets=(shortened,) if shortened else (),
                )
                candidate_block = (
                    f"SOURCE [{number}]\nAuthority category: {quality.category}\n"
                    + render_untrusted_source_data(
                        f"Title: {first.title}\nURL: {first.url}\n"
                        f"Retrieved for: {first.query or 'session research'}\n{shortened}"
                    )
                )
                block_tokens = estimate_tokens(candidate_block)
        references[number] = candidate_reference
        blocks.append(candidate_block)
        context_token_count += block_tokens
        if chunk_count >= max_chunks:
            break
    return "\n\n".join(blocks), references


def _render_reference_subset(
    references: dict[int, ReferenceContext], numbers: list[int]
) -> str:
    blocks: list[str] = []
    for number in numbers:
        reference = references[number]
        blocks.append(
            f"SOURCE [{number}]\n"
            + render_untrusted_source_data(
                f"Title: {reference.title}\nURL: {reference.url}\n"
                + "\n---\n".join(reference.snippets)
            )
        )
    return "\n\n".join(blocks) or "(no mapped source; do not invent claims)"


def _render_argument_blueprint(synthesis: EvidenceSynthesis) -> str:
    blueprint = {
        "central_thesis": synthesis.central_thesis,
        "argument_strategy": synthesis.argument_strategy,
        "writing_mode": synthesis.writing_mode,
        "opening_commitments": synthesis.opening_commitments,
        "conclusion_commitments": synthesis.conclusion_commitments,
        "sections": [
            {
                "number": index,
                "heading": section.heading,
                "core_claim": section.core_claim,
                "section_role": section.section_role,
                "depends_on_sections": section.depends_on_sections,
                "handoff_to_next": section.handoff_to_next,
                "avoid_repeating": section.avoid_repeating,
                "question_numbers": section.question_numbers,
            }
            for index, section in enumerate(synthesis.sections, start=1)
        ],
    }
    return json.dumps(blueprint, ensure_ascii=False)


def _citation_labels(markdown: str) -> set[int]:
    return {int(value) for value in re.findall(r"\[(\d+)]", markdown)}


def _global_edit_error(
    candidate: str,
    assembled: str,
    synthesis: EvidenceSynthesis,
    references: dict[int, ReferenceContext],
    plan: ResearchPlan,
) -> str | None:
    if not candidate.strip():
        return "global edit is empty"
    if len(candidate.strip()) < int(max(1, len(assembled.strip())) * 0.75):
        return "global edit removed too much of the section draft"
    candidate_citations = _citation_labels(candidate)
    assembled_citations = _citation_labels(assembled)
    invalid_citations = candidate_citations - set(references)
    if invalid_citations:
        return f"global edit introduced unknown source labels: {sorted(invalid_citations)}"
    dropped_citations = assembled_citations - candidate_citations
    if dropped_citations:
        return f"global edit dropped existing source labels: {sorted(dropped_citations)}"

    candidate_urls = set(re.findall(r"https?://[^\s)>]+", candidate))
    assembled_urls = set(re.findall(r"https?://[^\s)>]+", assembled))
    if candidate_urls - assembled_urls:
        return "global edit introduced a URL absent from the section draft"
    candidate_numbers = _noncitation_numeric_tokens(candidate)
    assembled_numbers = _noncitation_numeric_tokens(assembled)
    if candidate_numbers - assembled_numbers:
        return "global edit introduced a numeric fact absent from the section draft"

    if plan.writing.structure_is_explicit:
        candidate_headings = [
            heading.strip().casefold()
            for heading in re.findall(r"(?m)^#{1,6}\s+(.+?)\s*$", candidate)
        ]
        missing_headings = [
            heading
            for heading in plan.writing.structure
            if heading.strip().casefold() not in candidate_headings
        ]
        if missing_headings:
            return "global edit dropped required sections: " + "; ".join(missing_headings[:4])

    missing_claims = [
        section.heading
        for section in synthesis.sections
        if _lexical_support_score(section.core_claim or section.purpose, candidate) < 0.015
    ]
    if missing_claims:
        return "global edit lost section-level argument signals: " + "; ".join(
            missing_claims[:4]
        )

    opening = candidate[: max(800, len(candidate) // 3)]
    conclusion = candidate[-max(800, len(candidate) // 3) :]
    if synthesis.opening_commitments and all(
        _lexical_support_score(commitment, opening) < 0.01
        for commitment in synthesis.opening_commitments
    ):
        return "global edit opening does not reflect the argument blueprint"
    if synthesis.conclusion_commitments and all(
        _lexical_support_score(commitment, conclusion) < 0.01
        for commitment in synthesis.conclusion_commitments
    ):
        return "global edit conclusion does not reflect the argument blueprint"
    return None


def _noncitation_numeric_tokens(markdown: str) -> set[str]:
    without_citations = re.sub(r"\[(\d+)]", "", markdown)
    return set(
        re.findall(
            r"(?<![\w])\d+(?:[.,]\d+)?(?:%|％|ms|s|年|月|日|倍)?",
            without_citations,
            flags=re.IGNORECASE,
        )
    )


def _lexical_support_score(signal: str, text: str) -> float:
    ranked = rank_chunks(signal, [text], 1)
    return ranked[0][2] if ranked else 0.0


def _is_incremental_research_request(original: str, contextual: str) -> bool:
    text = f"{original}\n{contextual}".lower()
    markers = (
        "继续搜索",
        "继续调研",
        "补充搜索",
        "补充调研",
        "补充证据",
        "补充资料",
        "更新报告",
        "加入报告",
        "整合进",
        "基于刚才",
        "基于当前",
        "search further",
        "continue researching",
        "additional research",
        "add evidence",
        "update the report",
        "merge into",
    )
    return any(marker in text for marker in markers)


def _extract_report_reference_numbers(markdown: str) -> dict[str, int]:
    references: dict[str, int] = {}
    for match in re.finditer(
        r"^\[(\d+)]\s+\[[^\]]+]\((https?://[^)]+)\)",
        markdown,
        flags=re.MULTILINE,
    ):
        references[match.group(2)] = int(match.group(1))
    return references


_BIBLIOGRAPHY_HEADING = re.compile(
    r"(?im)^\s*(?:#{1,3}\s*)?(?:\*\*)?"
    r"(?:参考文献|参考资料|references|bibliography)(?:\*\*)?\s*$"
)


def _split_bibliography(markdown: str) -> tuple[str, str]:
    match = _BIBLIOGRAPHY_HEADING.search(markdown)
    if match is None:
        return markdown.rstrip(), ""
    return markdown[: match.start()].rstrip(), markdown[match.start() :].strip()


def _strip_bibliography(markdown: str) -> str:
    return _split_bibliography(markdown)[0]


def _compact_citation_numbers(
    markdown: str, references: dict[int, ReferenceContext]
) -> tuple[str, dict[int, ReferenceContext]]:
    cited_in_order: list[int] = []
    for value in re.findall(r"\[(\d+)]", markdown):
        number = int(value)
        if number in references and number not in cited_in_order:
            cited_in_order.append(number)
    mapping = {old: new for new, old in enumerate(cited_in_order, start=1)}
    compacted = re.sub(
        r"\[(\d+)]",
        lambda match: (
            f"[{mapping[int(match.group(1))]}]"
            if int(match.group(1)) in mapping
            else match.group(0)
        ),
        markdown,
    )
    compact_references = {
        new: ReferenceContext(
            number=new,
            source_id=references[old].source_id,
            title=references[old].title,
            url=references[old].url,
            fetched_at=references[old].fetched_at,
            snippets=references[old].snippets,
        )
        for old, new in mapping.items()
    }
    return compacted, compact_references


def _writer_citation_error(markdown: str, references: dict[int, ReferenceContext]) -> str | None:
    cited = {int(value) for value in re.findall(r"\[(\d+)]", markdown)}
    invalid = cited - set(references)
    if invalid:
        return f"unknown source labels: {sorted(invalid)}"
    if not cited:
        return "response contains no source labels"
    return None


def _writer_output_error(
    markdown: str,
    references: dict[int, ReferenceContext],
    request: str,
    plan: ResearchPlan,
) -> str | None:
    del request, plan
    if not markdown.strip():
        return "response is empty"
    citation_error = _writer_citation_error(markdown, references)
    if citation_error:
        return citation_error
    uncited_risky_claims = [
        claim.text
        for claim in extract_claims(_strip_bibliography(markdown))
        if not claim.citations and _is_high_risk_claim(claim.text)
    ]
    if uncited_risky_claims:
        preview = "; ".join(uncited_risky_claims[:4])
        return f"high-risk factual claims lack citations: {preview}"
    return None


def _render_bibliography(markdown: str, references: dict[int, ReferenceContext]) -> str:
    cited = {int(value) for value in re.findall(r"\[(\d+)]", markdown) if int(value) in references}
    if not cited:
        return markdown.rstrip() + "\n"
    bibliography = ["\n\n## 参考文献", ""]
    for number in sorted(cited):
        reference = references[number]
        bibliography.append(
            f"[{number}] [{reference.title}]({reference.url})"
            f"（抓取于 {reference.fetched_at.date().isoformat()}）"
        )
    return markdown.rstrip() + "\n" + "\n".join(bibliography) + "\n"


def _looks_english_query(query: str) -> bool:
    latin = len(re.findall(r"[A-Za-z]{2,}", query))
    cjk = len(re.findall(r"[\u3400-\u9fff]", query))
    return latin >= 3 and latin >= cjk / 2


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u9fff]", text))


def _requests_english_output(text: str) -> bool:
    lowered = text.lower()
    markers = (
        "用英文",
        "英文撰写",
        "英文报告",
        "输出英文",
        "in english",
        "english report",
        "write in english",
        "respond in english",
    )
    return any(marker in lowered for marker in markers)


def _response_language_instruction(text: str) -> str:
    if _contains_cjk(text) and not _requests_english_output(text):
        return "Write the entire user-visible response in Chinese."
    if _requests_english_output(text):
        return "Write the entire user-visible response in English."
    return "Use the same language as the newest user request."


def _validate_research_plan(output: object, request: str) -> ResearchPlan:
    plan = parse_research_plan(output)
    freshness_requested = _freshness_sensitive(request)
    if _contains_cjk(request) and not _requests_english_output(request):
        plan.writing.output_language = "Chinese"
    explicit_sections = _extract_explicit_sections(request)
    if _explicit_structure_requested(request) or explicit_sections:
        plan.writing.structure_is_explicit = True
        for section in explicit_sections:
            if section not in plan.writing.structure:
                plan.writing.structure.append(section)
    if plan.writing.structure_is_explicit and not plan.writing.structure:
        raise ValueError("The user requested an explicit structure but no sections were preserved")
    if _contains_cjk(request) and not any(
        _looks_english_query(item.query) for item in plan.queries
    ):
        raise ValueError(
            "A non-English research request must include at least one English search query "
            "for international primary or technical sources"
        )
    if not plan.research_questions:
        plan.research_questions = [request[:500]]
    valid_question_numbers = set(range(1, len(plan.research_questions) + 1))
    if not plan.requirements:
        plan.requirements = [
            ResearchRequirement(description=question, question_numbers=[number])
            for number, question in enumerate(plan.research_questions, start=1)
        ]
    for requirement in plan.requirements:
        requirement.question_numbers = [
            number for number in requirement.question_numbers if number in valid_question_numbers
        ]
        if not requirement.question_numbers:
            raise ValueError(
                f"Research requirement is not mapped to a valid question: "
                f"{requirement.description}"
            )
    plan_text = "\n".join(
        [
            *plan.research_questions,
            *(item.description for item in plan.requirements),
            plan.writing.purpose,
            plan.writing.deliverable,
            *plan.writing.structure,
        ]
    )
    missing_facets = [
        facet
        for facet in _extract_explicit_request_facets(request)
        if rank_chunks(facet, [plan_text], 1)[0][2] < 0.08
    ]
    if missing_facets:
        raise ValueError(
            "Research plan omitted explicit request facets: " + "; ".join(missing_facets[:4])
        )
    assigned_question_numbers: set[int] = set()
    for index, query in enumerate(plan.queries):
        if freshness_requested and query.freshness == "none":
            query.freshness = "year"
        query.question_numbers = [
            number for number in query.question_numbers if number in valid_question_numbers
        ]
        if not query.question_numbers:
            query.question_numbers = [index % len(plan.research_questions) + 1]
        assigned_question_numbers.update(query.question_numbers)
    for number in sorted(valid_question_numbers - assigned_question_numbers):
        plan.queries[(number - 1) % len(plan.queries)].question_numbers.append(number)
    return plan


def _validate_evidence_synthesis(
    output: object,
    plan: ResearchPlan,
    references: dict[int, ReferenceContext],
) -> EvidenceSynthesis:
    synthesis = parse_evidence_synthesis(output)
    _validate_evidence_synthesis_value(synthesis, plan, references)
    return synthesis


def _validate_evidence_synthesis_value(
    synthesis: EvidenceSynthesis,
    plan: ResearchPlan,
    references: dict[int, ReferenceContext],
) -> None:
    question_count = len(plan.research_questions)
    valid_questions = set(range(1, question_count + 1))
    valid_sources = set(references)
    headings: set[str] = set()
    mapped_questions: set[int] = set()
    for section_number, section in enumerate(synthesis.sections, start=1):
        normalized_heading = section.heading.strip().casefold()
        if normalized_heading in headings:
            raise ValueError(f"Duplicate outline heading: {section.heading}")
        headings.add(normalized_heading)
        invalid_sources = set(section.source_numbers) - valid_sources
        if invalid_sources:
            raise ValueError(
                f"Outline section {section.heading} uses unknown sources: "
                f"{sorted(invalid_sources)}"
            )
        if not section.source_numbers:
            raise ValueError(f"Outline section has no supporting source: {section.heading}")
        invalid_questions = set(section.question_numbers) - valid_questions
        if invalid_questions:
            raise ValueError(
                f"Outline section {section.heading} uses unknown research questions: "
                f"{sorted(invalid_questions)}"
            )
        if not section.question_numbers:
            raise ValueError(f"Outline section maps no research question: {section.heading}")
        invalid_dependencies = [
            dependency
            for dependency in section.depends_on_sections
            if dependency < 1 or dependency >= section_number
        ]
        if invalid_dependencies:
            raise ValueError(
                f"Outline section {section.heading} has non-prior dependencies: "
                f"{invalid_dependencies}"
            )
        section.core_claim = section.core_claim.strip() or section.purpose
        section.section_role = (
            section.section_role.strip() or "Develop the assigned part of the argument."
        )
        section.depends_on_sections = list(dict.fromkeys(section.depends_on_sections))
        section.source_numbers = list(dict.fromkeys(section.source_numbers))
        section.question_numbers = list(dict.fromkeys(section.question_numbers))
        mapped_questions.update(section.question_numbers)
    uncovered = set(synthesis.uncovered_question_numbers)
    if uncovered - valid_questions:
        raise ValueError(f"Unknown uncovered research questions: {sorted(uncovered)}")
    if mapped_questions & uncovered:
        raise ValueError("A research question cannot be both mapped and uncovered")
    missing = valid_questions - mapped_questions - uncovered
    if missing:
        raise ValueError(f"Outline omitted research questions: {sorted(missing)}")
    if not synthesis.opening_commitments:
        synthesis.opening_commitments = [synthesis.central_thesis]
    if not synthesis.conclusion_commitments:
        synthesis.conclusion_commitments = [synthesis.central_thesis]
    if plan.writing.structure_is_explicit and plan.writing.structure:
        generated_headings = [item.heading for item in synthesis.sections]
        missing_headings = [
            heading
            for heading in plan.writing.structure
            if rank_chunks(heading, generated_headings, 1)[0][2] < 0.08
        ]
        if missing_headings:
            raise ValueError(
                "Outline did not preserve explicit user sections: "
                + "; ".join(missing_headings[:4])
            )


def _extract_explicit_request_facets(request: str) -> list[str]:
    facets: list[str] = []
    for match in re.finditer(r"(?m)^\s*(?:[-*]|\d+[.)、])\s*(.{3,160})$", request):
        facets.append(match.group(1).strip())
    clauses = [item.strip() for item in re.split(r"[；;。\n]", request) if item.strip()]
    markers = ("比较", "对比", "分别", "包括", "覆盖", "重点", "限制", "风险", "成本")
    facets.extend(
        clause
        for clause in clauses
        if 4 <= len(clause) <= 160 and any(marker in clause for marker in markers)
    )
    return list(dict.fromkeys(facets))[:8]


def _explicit_structure_requested(request: str) -> bool:
    lowered = request.lower()
    markers = (
        "按以下结构",
        "按照以下结构",
        "以下章节",
        "章节必须",
        "目录如下",
        "include these sections",
        "use the following structure",
        "required sections",
    )
    return any(marker in lowered for marker in markers)


def _requires_serial_writing(request: str) -> bool:
    lowered = request.lower()
    markers = (
        "强时间线",
        "按时间顺序",
        "因果链",
        "演进过程",
        "逐步推导",
        "timeline",
        "chronological",
        "causal chain",
        "step-by-step derivation",
    )
    return any(marker in lowered for marker in markers)


def _extract_explicit_sections(request: str) -> list[str]:
    marker = re.search(
        r"(?:按(?:照)?以下结构|以下章节|目录如下|include these sections|"
        r"use the following structure|required sections)\s*[:：]?",
        request,
        flags=re.IGNORECASE,
    )
    if marker is None:
        return []
    declared_structure = request[marker.end() :]
    sections = [
        match.group(1).strip()
        for match in re.finditer(
            r"(?m)^\s*(?:[-*]|\d+[.)、])\s*(.{2,80})$",
            declared_structure,
        )
    ]
    first_line = declared_structure.splitlines()[0].strip() if declared_structure else ""
    if first_line:
        sections.extend(
            item.strip()
            for item in re.split(r"[、,，;；]", first_line)
            if 2 <= len(item.strip()) <= 80
        )
    return list(dict.fromkeys(sections))[:12]


def _fallback_research_plan(request: str) -> ResearchPlan:
    explicit_sections = _extract_explicit_sections(request)
    output_language = (
        "English"
        if _requests_english_output(request)
        else "Chinese"
        if _contains_cjk(request)
        else "same as the request"
    )
    lowered = request.lower()
    use_bullets = any(
        marker in lowered for marker in ("ppt", "slide", "bullet", "要点", "提纲", "清单")
    )
    if any(marker in lowered for marker in ("introduction", "论文", "学术")):
        deliverable = "academic prose"
        tone = "academic and analytical"
    elif use_bullets:
        deliverable = "structured slide or bullet outline"
        tone = "concise and presentation-ready"
    else:
        deliverable = "coherent research report"
        tone = "clear and analytical"
    english_query = (
        f"{request} research paper official documentation primary source"
        if not _contains_cjk(request)
        else "AI technical research official documentation primary sources related to "
        + " ".join(re.findall(r"[A-Za-z][A-Za-z0-9_-]*", request))[:180]
    )
    if len(english_query.split()) < 4:
        english_query = "technical research official documentation primary sources latest"
    freshness = "year" if _freshness_sensitive(request) else "none"
    return ResearchPlan(
        title=request[:300],
        research_questions=[request[:500]],
        requirements=[
            ResearchRequirement(description=request[:500], question_numbers=[1])
        ],
        queries=[
            SearchQuery(
                query=request[:300],
                purpose="Find directly relevant sources in the user's language",
                language="Chinese" if _contains_cjk(request) else "English",
                preferred_source_types=["official documentation", "paper"],
                question_numbers=[1],
                freshness=freshness,
            ),
            SearchQuery(
                query=english_query[:300],
                purpose="Find international primary and technical sources",
                language="English",
                preferred_source_types=["paper", "standard", "official documentation"],
                question_numbers=[1],
                freshness=freshness,
            ),
        ],
        writing={
            "output_language": output_language,
            "deliverable": deliverable,
            "tone": tone,
            "use_bullets": use_bullets,
            "citation_density": "selective",
            "structure": explicit_sections,
            "structure_is_explicit": bool(explicit_sections),
        },
    )


def _freshness_sensitive(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in ("最新", "近期", "今年", "趋势", "current", "latest", "recent", "trend")
    )


def _render_evidence_inventory(
    evidence: list[EvidenceView], research_questions: list[str] | None = None
) -> str:
    by_source: dict[uuid.UUID, list[EvidenceView]] = defaultdict(list)
    for item in evidence:
        by_source[item.source_id].append(item)
    blocks = []
    for number, items in enumerate(by_source.values(), start=1):
        first = items[0]
        quality = assess_source_quality(first.url, first.title)
        selected: list[EvidenceView] = []
        for question in research_questions or []:
            ranked = rank_chunks(question, [item.content for item in items], 1)
            if ranked:
                candidate = items[ranked[0][0]]
                if candidate not in selected:
                    selected.append(candidate)
        for item in sorted(items, key=lambda value: value.relevance_score, reverse=True):
            if item not in selected:
                selected.append(item)
            if len(selected) >= 3:
                break
        excerpts = " ".join(item.content[:400].replace("\n", " ") for item in selected[:3])
        blocks.append(
            f"{number}. {first.title} | {quality.category} | {first.url}\n{excerpts[:1200]}"
        )
    return "\n\n".join(blocks[:16]) or "(no evidence)"


def _render_conversation_context(summary: str, memory: dict) -> str:
    active_topic = str(memory.get("active_topic", "")).strip()
    preferences = memory.get("writing_preferences", [])
    return (
        f"Session summary: {summary[:3000] or '(empty)'}\n"
        f"Active topic: {active_topic or '(unspecified)'}\n"
        f"Writing preferences: {json.dumps(preferences, ensure_ascii=False)}"
    )


def _final_quality(written: WrittenText, audit: ReportAudit) -> tuple[str, str | None]:
    if written.quality_status != "verified":
        return written.quality_status, written.quality_warning
    if audit.verification_status != "completed":
        return "needs_revision", "引用审核未完成；结果已保留，可在当前会话继续修正。"
    metrics = audit.metrics
    coverage_warning = None
    if metrics.planned_question_coverage < 1.0:
        if not written.incremental_update:
            return (
                "needs_revision",
                "研究纲要仍有问题未获得足够证据覆盖；结果已保存，可继续补充调研。",
            )
        coverage_warning = (
            "本轮新增证据未覆盖增量计划的全部问题；已保留原报告并合并有支撑的更新。"
        )
    if not written.incremental_update and metrics.report_question_coverage < 0.8:
        return (
            "needs_revision",
            "快速完整性检查发现报告可能遗漏部分研究问题；结果已保存，可继续修正。",
        )
    if audit.verification_method == "heuristic":
        uncited_risky_claims = [
            claim
            for claim in audit.claims
            if not claim.citations and _is_high_risk_claim(claim.text)
        ]
        sparse_citations = metrics.citation_recall < 0.4 and (
            metrics.citation_density_per_1000_chars < 2.0 or metrics.cited_source_count < 2
        )
        if uncited_risky_claims or sparse_citations:
            return (
                "needs_revision",
                "快速检查发现部分重要论断缺少引用；结果已保存，可继续修正。",
            )
        return "citation_integrity_checked", coverage_warning
    if metrics.citation_recall < 0.6 or metrics.citation_support_rate < 0.6:
        return (
            "needs_revision",
            "结果已保存，但部分重要论断的引用覆盖或支撑度不足，建议继续修正。",
        )
    return "verified", coverage_warning


def _select_risky_grounding_pairs(
    audit: ReportAudit,
) -> list[tuple[ExtractedClaim, CitationCheck]]:
    claims = {item.ordinal: item for item in audit.claims}
    selected = []
    for check in audit.citation_checks:
        claim = claims.get(check.claim_ordinal)
        if claim is None or check.verdict == "supported":
            continue
        if not _is_high_risk_claim(claim.text):
            continue
        selected.append((claim, check))
    return sorted(
        selected,
        key=lambda item: (
            item[1].verdict == "unsupported",
            1.0 - item[1].confidence,
        ),
        reverse=True,
    )


def _is_high_risk_claim(text: str) -> bool:
    lowered = text.lower()
    if re.search(
        r"\d+(?:\.\d+)?\s*(?:%|％|倍|ms|s|年|月|日)?|(?:百|千|万|亿)级|每(?:日|周|月|季度|年)",
        text,
    ):
        return True
    markers = (
        "causes",
        "leads to",
        "outperforms",
        "better than",
        "worse than",
        "the first",
        "the only",
        "highest",
        "lowest",
        "导致",
        "优于",
        "高于",
        "低于",
        "首次",
        "唯一",
        "最高",
        "最低",
    )
    return any(marker in lowered for marker in markers)


def _grounding_repair_error(
    candidate: str,
    previous: str,
    references: dict[int, ReferenceContext],
    request: str,
    plan: ResearchPlan,
) -> str | None:
    error = _writer_output_error(candidate, references, request, plan)
    if error:
        return error
    previous_length = max(1, len(previous.strip()))
    if len(candidate.strip()) < int(previous_length * 0.7):
        return "correction removed too much of the report"
    previous_headings = re.findall(r"(?m)^#{1,3}\s+(.+?)\s*$", previous)
    if any(heading not in candidate for heading in previous_headings):
        return "correction dropped an existing heading"
    lowered = candidate.lower()
    contamination = (
        "citation audit found",
        "the verification found",
        "verification result:",
        "引用检查结果：",
        "审核结果显示",
        "根据审计结果",
    )
    if any(marker in lowered for marker in contamination):
        return "correction exposed internal verification text"
    return None


def _quick_citation_check(
    claim: ExtractedClaim,
    reference: ReferenceContext,
    *,
    semantic_score: float | None = None,
) -> CitationCheck:
    source_text = "\n".join(reference.snippets)
    ranked = rank_chunks(claim.text, [source_text], 1)
    overlap = ranked[0][2] if ranked else 0.0
    claim_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", claim.text))
    source_numbers = set(re.findall(r"\b\d+(?:\.\d+)?%?\b", source_text))
    numbers_match = claim_numbers.issubset(source_numbers)
    semantic = semantic_score or 0.0
    if (overlap >= 0.28 or semantic >= 0.55) and numbers_match:
        verdict = "supported"
    elif (overlap >= 0.12 or semantic >= 0.38) and (numbers_match or not claim_numbers):
        verdict = "partially_supported"
    else:
        verdict = "unsupported"
    return CitationCheck(
        claim_ordinal=claim.ordinal,
        source_number=reference.number,
        verdict=verdict,
        confidence=min(0.95, max(0.2, overlap, semantic)),
        rationale=(
            f"Deterministic lexical coverage={overlap:.2f}; "
            f"multilingual semantic similarity={semantic:.2f}; "
            f"numeric values {'matched' if numbers_match else 'did not all match'}."
        ),
    )


def _preserve_report_bibliography(edited: str, previous: str) -> str:
    edited_body, _edited_bibliography = _split_bibliography(edited)
    _previous_body, previous_bibliography = _split_bibliography(previous)
    if not previous_bibliography:
        return edited_body
    return f"{edited_body}\n\n{previous_bibliography}\n"


def _fast_route_decision(
    content: str,
    memory_summary: str,
    *,
    has_evidence: bool,
) -> RouteDecision | None:
    """Resolve only high-confidence intents; ambiguous messages still use the model router."""

    lowered = content.lower().strip()
    incremental_research_markers = (
        "继续搜索",
        "继续调研",
        "补充搜索",
        "补充调研",
        "补充资料",
        "补充证据",
        "查找最新",
        "搜索最新",
        "search further",
        "continue researching",
        "additional research",
        "find new sources",
        "new research",
    )
    rewrite_markers = (
        "改写",
        "重写",
        "压缩",
        "润色",
        "扩写",
        "改成",
        "替换成",
        "删掉",
        "删除",
        "统一术语",
        "rephrase",
        "rewrite",
        "shorten",
        "restyle",
        "translate the report",
        "replace ",
    )
    answer_markers = (
        "基于当前报告",
        "根据当前报告",
        "根据报告",
        "基于上面的报告",
        "用一句话",
        "用两句话",
        "用三句话",
        "告诉我",
        "解释一下",
        "总结一下",
        "based on the current report",
        "according to the report",
        "in one sentence",
        "in two sentences",
        "in three sentences",
        "tell me",
        "summarize",
    )
    if any(marker in lowered for marker in incremental_research_markers):
        mode = "research"
    elif has_evidence and any(marker in lowered for marker in rewrite_markers):
        mode = "rewrite"
    elif has_evidence and any(marker in lowered for marker in answer_markers):
        mode = "answer"
    elif has_evidence and len(content) <= 240 and lowered.endswith(("?", "？")):
        mode = "answer"
    else:
        return None
    return RouteDecision(
        mode=mode,
        reason="High-confidence deterministic intent fast path",
        standalone_request=content,
        memory_summary=(memory_summary + "\n" + content)[-4000:],
        active_topic="",
    )


def _fallback_route_decision(content: str, memory_summary: str) -> RouteDecision:
    lowered = content.lower()
    rewrite_markers = (
        "改写",
        "重写",
        "压缩",
        "润色",
        "改成",
        "rephrase",
        "rewrite",
        "shorten",
        "restyle",
    )
    research_markers = (
        "搜索",
        "调研",
        "补充资料",
        "最新",
        "查找",
        "search",
        "research",
        "latest",
        "new sources",
    )
    if any(marker in lowered for marker in rewrite_markers):
        mode = "rewrite"
    elif any(marker in lowered for marker in research_markers):
        mode = "research"
    else:
        mode = "answer"
    return RouteDecision(
        mode=mode,
        reason="Deterministic fallback based on explicit message intent",
        standalone_request=content,
        memory_summary=(memory_summary + "\n" + content)[:4000],
        active_topic=content[:500],
    )
