import hashlib
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .evidence import DocumentChunkData, rank_chunks
from .models import (
    CitationVerification,
    Claim,
    Conversation,
    ConversationMemorySnapshot,
    ConversationMessage,
    DocumentChunk,
    DocumentEmbedding,
    Evidence,
    ReportExport,
    ReportSpan,
    ReportVersion,
    ResearchRun,
    RunEvent,
    SectionEvidenceMap,
    Source,
    SourceAssessment,
    SourceSnapshot,
)
from .schemas import (
    ConversationMessageResult,
    ConversationSummary,
    FetchedDocument,
    QueuedRun,
    ReportAudit,
    RetryCounts,
    RunEventResult,
    RunStatus,
    UsageCounts,
)


@dataclass(frozen=True)
class EvidenceView:
    evidence_id: uuid.UUID
    source_id: uuid.UUID
    title: str
    url: str
    fetched_at: datetime
    content: str
    relevance_score: float
    query: str = ""
    ordinal: int = 0
    content_type: str = ""
    content_hash: str = ""
    snapshot_id: uuid.UUID | None = None
    chunk_id: uuid.UUID | None = None
    parent_chunk_id: uuid.UUID | None = None
    chunk_type: str = "passage"
    heading_path: tuple[str, ...] = ()
    sibling_index: int = 0
    strategy_version: str = ""


@dataclass(frozen=True)
class DocumentChunkView:
    chunk_id: uuid.UUID
    snapshot_id: uuid.UUID
    source_id: uuid.UUID
    title: str
    url: str
    fetched_at: datetime
    ordinal: int
    strategy_version: str
    chunk_type: str
    parent_chunk_id: uuid.UUID | None
    previous_chunk_id: uuid.UUID | None
    next_chunk_id: uuid.UUID | None
    sibling_index: int
    passage_index: int
    heading_path: tuple[str, ...]
    char_start: int
    char_end: int
    token_estimate: int
    content_hash: str
    content: str
    content_type: str


@dataclass(frozen=True)
class SourceDocumentView:
    source_id: uuid.UUID
    snapshot_id: uuid.UUID
    title: str
    url: str
    fetched_at: datetime
    text: str
    content_type: str
    content_hash: str


@dataclass(frozen=True)
class ReportSpanView:
    span_id: uuid.UUID
    report_version_id: uuid.UUID
    ordinal: int
    section_heading: str
    span_type: str
    char_start: int
    char_end: int
    text: str
    citations: tuple[int, ...]


@dataclass(frozen=True)
class SpanEvidenceView:
    span_id: uuid.UUID
    source_id: uuid.UUID
    chunk_id: uuid.UUID | None
    title: str
    url: str
    content: str
    mapping_type: str
    relevance_score: float


@dataclass(frozen=True)
class ReportExportView:
    export_id: uuid.UUID
    report_version_id: uuid.UUID
    format: str
    template_version: str
    content_hash: str
    artifact_hash: str
    artifact_path: str
    byte_size: int
    created_at: datetime
    updated_at: datetime


def _report_export_view(item: ReportExport) -> ReportExportView:
    return ReportExportView(
        export_id=item.id,
        report_version_id=item.report_version_id,
        format=item.format,
        template_version=item.template_version,
        content_hash=item.content_hash,
        artifact_hash=item.artifact_hash,
        artifact_path=item.artifact_path,
        byte_size=item.byte_size,
        created_at=item.created_at,
        updated_at=item.updated_at,
    )


@dataclass(frozen=True)
class MemorySnapshotView:
    version: int
    through_message_id: uuid.UUID | None
    summary: str
    state: dict
    source_token_estimate: int
    summary_token_estimate: int
    created_at: datetime


def _extract_report_spans(markdown: str) -> list[dict]:
    bibliography = re.search(
        r"(?im)^\s*(?:#{1,3}\s*)?(?:参考文献|参考资料|references|bibliography)\s*$",
        markdown,
    )
    body = markdown[: bibliography.start()] if bibliography else markdown
    spans: list[dict] = []
    section_heading = ""
    for match in re.finditer(r"\S(?:.*?)(?=\n\s*\n|\Z)", body, flags=re.DOTALL):
        raw = match.group(0)
        lines = raw.splitlines()
        heading = re.match(r"^#{1,6}\s+(.+?)\s*$", lines[0])
        if heading is not None:
            section_heading = heading.group(1).strip()
            raw = "\n".join(lines[1:]).strip()
            if not raw:
                continue
        text = raw.strip()
        if not text:
            continue
        relative = match.group(0).find(text)
        char_start = match.start() + max(0, relative)
        spans.append(
            {
                "ordinal": len(spans) + 1,
                "section_heading": section_heading,
                "span_type": "paragraph",
                "char_start": char_start,
                "char_end": char_start + len(text),
                "text": text,
                "citations": [int(value) for value in re.findall(r"\[(\d+)]", text)],
                "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
    return spans


async def _persist_document_chunks(
    session: AsyncSession,
    snapshot_id: uuid.UUID,
    chunks: list[DocumentChunkData],
) -> dict[int, DocumentChunk]:
    if not chunks:
        return {}
    strategy_versions = {chunk.strategy_version for chunk in chunks}
    if len(strategy_versions) != 1:
        raise ValueError("Document chunks must use one strategy version per snapshot write")
    strategy_version = next(iter(strategy_versions))
    existing = (
        await session.scalars(
            select(DocumentChunk).where(
                DocumentChunk.snapshot_id == snapshot_id,
                DocumentChunk.strategy_version == strategy_version,
            )
        )
    ).all()
    chunks_by_ordinal = {chunk.ordinal: chunk for chunk in existing}
    ids_by_ordinal = {chunk.ordinal: chunk.id for chunk in existing}
    for chunk in chunks:
        ids_by_ordinal.setdefault(chunk.ordinal, uuid.uuid4())

    neighbors: dict[int, tuple[uuid.UUID | None, uuid.UUID | None]] = {}
    passages_by_parent: dict[int, list[DocumentChunkData]] = {}
    for chunk in chunks:
        if chunk.chunk_type == "passage" and chunk.parent_ordinal is not None:
            passages_by_parent.setdefault(chunk.parent_ordinal, []).append(chunk)
    for passages in passages_by_parent.values():
        ordered = sorted(passages, key=lambda item: item.sibling_index)
        for index, chunk in enumerate(ordered):
            previous_id = ids_by_ordinal[ordered[index - 1].ordinal] if index > 0 else None
            next_id = (
                ids_by_ordinal[ordered[index + 1].ordinal]
                if index + 1 < len(ordered)
                else None
            )
            neighbors[chunk.ordinal] = previous_id, next_id

    for chunk in chunks:
        if chunk.ordinal in chunks_by_ordinal:
            continue
        row = DocumentChunk(
            id=ids_by_ordinal[chunk.ordinal],
            snapshot_id=snapshot_id,
            ordinal=chunk.ordinal,
            strategy_version=chunk.strategy_version,
            chunk_type=chunk.chunk_type,
            # Self-referential links are assigned after every row exists. PostgreSQL
            # checks these non-deferrable foreign keys row by row during bulk inserts.
            parent_chunk_id=None,
            previous_chunk_id=None,
            next_chunk_id=None,
            sibling_index=chunk.sibling_index,
            passage_index=chunk.passage_index,
            heading_path=list(chunk.heading_path),
            char_start=chunk.char_start,
            char_end=chunk.char_end,
            token_estimate=chunk.token_estimate,
            content_hash=chunk.content_hash,
            content=chunk.content,
            chunk_metadata={"strategy_version": chunk.strategy_version},
        )
        session.add(row)
        chunks_by_ordinal[chunk.ordinal] = row
    await session.flush()
    for chunk in chunks:
        row = chunks_by_ordinal[chunk.ordinal]
        previous_id, next_id = neighbors.get(chunk.ordinal, (None, None))
        row.parent_chunk_id = (
            ids_by_ordinal.get(chunk.parent_ordinal)
            if chunk.parent_ordinal is not None
            else None
        )
        row.previous_chunk_id = previous_id
        row.next_chunk_id = next_id
    await session.flush()
    return chunks_by_ordinal


async def _link_unassigned_evidence_to_chunks(
    session: AsyncSession,
    snapshot_id: uuid.UUID,
    chunks_by_ordinal: dict[int, DocumentChunk],
) -> int:
    passages = [
        chunk for chunk in chunks_by_ordinal.values() if chunk.chunk_type == "passage"
    ]
    if not passages:
        return 0
    unassigned_rows = (
        await session.scalars(
            select(Evidence).where(
                Evidence.snapshot_id == snapshot_id,
                Evidence.chunk_id.is_(None),
            )
        )
    ).all()
    by_content = {chunk.content: chunk for chunk in passages}
    linked = 0
    for evidence in unassigned_rows:
        chunk = by_content.get(evidence.content)
        if chunk is None:
            ranked = rank_chunks(
                evidence.content,
                [candidate.content for candidate in passages],
                1,
            )
            if ranked and ranked[0][2] >= 0.35:
                chunk = passages[ranked[0][0]]
        if chunk is not None:
            evidence.chunk_id = chunk.id
            linked += 1
    return linked


class ResearchRepository:
    def __init__(self, factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = factory

    async def load_document_embeddings(
        self,
        text_hashes: list[str],
        *,
        model_name: str,
        input_version: str,
    ) -> dict[str, list[float]]:
        if not text_hashes:
            return {}
        statement = select(DocumentEmbedding).where(
            DocumentEmbedding.text_hash.in_(set(text_hashes)),
            DocumentEmbedding.model_name == model_name,
            DocumentEmbedding.input_version == input_version,
        )
        async with self._factory() as session:
            rows = (await session.scalars(statement)).all()
        return {
            row.text_hash: [float(value) for value in row.embedding]
            for row in rows
            if len(row.embedding) == row.dimensions
        }

    async def save_document_embeddings(
        self,
        embeddings: dict[str, list[float]],
        *,
        model_name: str,
        input_version: str,
    ) -> None:
        rows = [
            {
                "id": uuid.uuid4(),
                "text_hash": text_hash,
                "model_name": model_name,
                "input_version": input_version,
                "dimensions": len(vector),
                "embedding": vector,
                "created_at": datetime.now(UTC),
            }
            for text_hash, vector in embeddings.items()
            if vector
        ]
        if not rows:
            return
        statement = pg_insert(DocumentEmbedding).values(rows).on_conflict_do_nothing(
            index_elements=["text_hash", "model_name", "input_version"]
        )
        async with self._factory() as session, session.begin():
            await session.execute(statement)

    async def create_conversation_and_run(
        self,
        query: str,
        conversation_id: uuid.UUID | None = None,
        *,
        kind: str = "research",
        max_attempts: int = 3,
        requested_mode: str | None = None,
        resolved_mode: str | None = None,
    ) -> tuple[Conversation, ResearchRun]:
        async with self._factory() as session, session.begin():
            conversation = None
            if conversation_id is not None:
                conversation = await session.get(Conversation, conversation_id)
                if conversation is None:
                    raise ValueError(f"Conversation not found: {conversation_id}")
            if conversation is None:
                conversation = Conversation(
                    title=query[:300],
                    memory_summary=query[:2000],
                    memory={"active_topic": query[:500], "writing_preferences": []},
                )
                session.add(conversation)
                await session.flush()
            run = ResearchRun(
                conversation_id=conversation.id,
                query=query,
                kind=kind,
                max_attempts=max_attempts,
                requested_mode=requested_mode,
                resolved_mode=resolved_mode,
            )
            session.add(run)
            await session.flush()
            session.add(
                RunEvent(
                    run_id=run.id,
                    kind="queued",
                    message=f"{kind} run queued",
                    data={"kind": kind},
                )
            )
            return conversation, run

    async def enqueue_run(
        self,
        query: str,
        conversation_id: uuid.UUID | None,
        *,
        kind: str,
        max_attempts: int,
    ) -> QueuedRun:
        conversation, run = await self.create_conversation_and_run(
            query,
            conversation_id,
            kind=kind,
            max_attempts=max_attempts,
            requested_mode=kind,
            resolved_mode=kind,
        )
        return QueuedRun(
            conversation_id=conversation.id,
            run_id=run.id,
            status=run.status,
            phase=run.phase,
            requested_mode=run.requested_mode,
            resolved_mode=run.resolved_mode,
            contextual_query=run.contextual_query,
            checkpoint=dict(run.checkpoint or {}),
        )

    async def enqueue_message(
        self,
        content: str,
        conversation_id: uuid.UUID | None,
        *,
        mode: str,
        max_attempts: int,
    ) -> QueuedRun:
        resolved_mode = mode if mode != "auto" else None
        async with self._factory() as session, session.begin():
            conversation = None
            if conversation_id is not None:
                conversation = await session.get(Conversation, conversation_id)
                if conversation is None:
                    raise ValueError(f"Conversation not found: {conversation_id}")
            if conversation is None:
                conversation = Conversation(
                    title=content[:300],
                    memory_summary=content[:2000],
                    memory={"active_topic": content[:500], "writing_preferences": []},
                )
                session.add(conversation)
                await session.flush()
            conversation.updated_at = datetime.now(UTC)
            run = ResearchRun(
                conversation_id=conversation.id,
                query=content,
                kind="message",
                max_attempts=max_attempts,
                requested_mode=mode,
                resolved_mode=resolved_mode,
            )
            session.add(run)
            await session.flush()
            session.add(
                RunEvent(
                    run_id=run.id,
                    kind="queued",
                    message="message run queued",
                    data={"kind": "message", "requested_mode": mode},
                )
            )
            session.add(
                ConversationMessage(
                    conversation_id=conversation.id,
                    run_id=run.id,
                    role="user",
                    content=content,
                    details={"requested_mode": mode},
                )
            )
            if resolved_mode is not None:
                session.add(
                    RunEvent(
                        run_id=run.id,
                        kind="route_selected",
                        message=f"Message explicitly routed to {resolved_mode}",
                        data={
                            "mode": resolved_mode,
                            "reason": "User explicitly selected the mode",
                            "automatic": False,
                        },
                    )
                )
            await session.flush()
            result = QueuedRun(
                conversation_id=conversation.id,
                run_id=run.id,
                status=run.status,
                phase=run.phase,
                requested_mode=mode,
                resolved_mode=resolved_mode,
            )
        return result

    async def get_run(self, run_id: uuid.UUID) -> ResearchRun:
        async with self._factory() as session:
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            return run

    async def claim_next_run(self, worker_id: str, *, lease_seconds: int) -> ResearchRun | None:
        now = datetime.now(UTC)
        eligible = or_(
            and_(
                ResearchRun.status.in_(("queued", "retry_wait")),
                ResearchRun.available_at <= now,
            ),
            and_(ResearchRun.status == "running", ResearchRun.lease_expires_at < now),
        )
        eligible = and_(eligible, ResearchRun.attempt_count < ResearchRun.max_attempts)
        async with self._factory() as session, session.begin():
            run = await session.scalar(
                select(ResearchRun)
                .where(eligible)
                .order_by(ResearchRun.available_at, ResearchRun.created_at)
                .with_for_update(skip_locked=True)
                .limit(1)
            )
            if run is None:
                return None
            recovered = run.status == "running"
            run.status = "running"
            run.phase = "recovering" if recovered else "starting"
            run.attempt_count += 1
            run.claimed_by = worker_id
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(seconds=lease_seconds)
            if run.started_at is None:
                run.started_at = now
            session.add(
                RunEvent(
                    run_id=run.id,
                    kind="recovered" if recovered else "claimed",
                    message=(
                        f"Expired lease recovered by {worker_id}"
                        if recovered
                        else f"Run claimed by {worker_id}"
                    ),
                    data={"worker_id": worker_id, "attempt": run.attempt_count},
                )
            )
            await session.flush()
            return run

    async def claim_run(
        self, run_id: uuid.UUID, worker_id: str, *, lease_seconds: int
    ) -> ResearchRun | None:
        """Claim one known run for the interactive development worker."""
        now = datetime.now(UTC)
        eligible = or_(
            and_(
                ResearchRun.status.in_(("queued", "retry_wait")),
                ResearchRun.available_at <= now,
            ),
            and_(ResearchRun.status == "running", ResearchRun.lease_expires_at < now),
        )
        async with self._factory() as session, session.begin():
            run = await session.scalar(
                select(ResearchRun)
                .where(
                    ResearchRun.id == run_id,
                    eligible,
                    ResearchRun.attempt_count < ResearchRun.max_attempts,
                )
                .with_for_update(skip_locked=True)
            )
            if run is None:
                return None
            recovered = run.status == "running"
            run.status = "running"
            run.phase = "recovering" if recovered else "starting"
            run.attempt_count += 1
            run.claimed_by = worker_id
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(seconds=lease_seconds)
            if run.started_at is None:
                run.started_at = now
            session.add(
                RunEvent(
                    run_id=run.id,
                    kind="recovered" if recovered else "claimed",
                    message=(
                        f"Expired lease recovered by {worker_id}"
                        if recovered
                        else f"Run claimed by {worker_id}"
                    ),
                    data={"worker_id": worker_id, "attempt": run.attempt_count},
                )
            )
            await session.flush()
            return run

    async def fail_exhausted_expired_runs(self) -> int:
        now = datetime.now(UTC)
        async with self._factory() as session, session.begin():
            runs = (
                await session.scalars(
                    select(ResearchRun)
                    .where(
                        ResearchRun.status == "running",
                        ResearchRun.lease_expires_at < now,
                        ResearchRun.attempt_count >= ResearchRun.max_attempts,
                    )
                    .with_for_update(skip_locked=True)
                )
            ).all()
            for run in runs:
                run.status = "failed"
                run.phase = "failed"
                run.error = "Worker lease expired after the final allowed attempt"
                run.completed_at = now
                run.claimed_by = None
                run.lease_expires_at = None
                session.add(
                    RunEvent(
                        run_id=run.id,
                        kind="failed",
                        message=run.error,
                        data={"attempt": run.attempt_count},
                    )
                )
            return len(runs)

    async def heartbeat(self, run_id: uuid.UUID, worker_id: str, *, lease_seconds: int) -> bool:
        now = datetime.now(UTC)
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None or run.status != "running" or run.claimed_by != worker_id:
                return False
            run.heartbeat_at = now
            run.lease_expires_at = now + timedelta(seconds=lease_seconds)
            return True

    async def reset_attempt_outputs(self, run_id: uuid.UUID) -> None:
        """Remove incomplete presentation outputs while retaining plan and Evidence checkpoints."""
        async with self._factory() as session, session.begin():
            await session.execute(delete(ReportVersion).where(ReportVersion.run_id == run_id))
            await session.execute(
                delete(ConversationMessage).where(
                    ConversationMessage.run_id == run_id,
                    ConversationMessage.role == "assistant",
                )
            )
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            run.error = None

    async def set_resolved_mode(
        self,
        run_id: uuid.UUID,
        mode: str,
        reason: str,
        *,
        automatic: bool,
        contextual_query: str | None = None,
        memory_summary: str | None = None,
        active_topic: str | None = None,
        writing_preferences: list[str] | None = None,
    ) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            run.resolved_mode = mode
            if contextual_query:
                run.contextual_query = contextual_query
            conversation = await session.get(Conversation, run.conversation_id)
            if conversation is not None:
                if memory_summary:
                    conversation.memory_summary = memory_summary
                memory = dict(conversation.memory or {})
                if active_topic:
                    memory["active_topic"] = active_topic
                if writing_preferences is not None:
                    memory["writing_preferences"] = writing_preferences
                conversation.memory = memory
                conversation.updated_at = datetime.now(UTC)
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind="route_selected",
                    message=f"Message routed to {mode}",
                    data={
                        "mode": mode,
                        "reason": reason,
                        "automatic": automatic,
                        "contextual_query": contextual_query,
                    },
                )
            )

    async def get_conversation_memory(self, conversation_id: uuid.UUID) -> tuple[str, dict]:
        async with self._factory() as session:
            conversation = await session.get(Conversation, conversation_id)
            if conversation is None:
                raise ValueError(f"Conversation not found: {conversation_id}")
            return conversation.memory_summary or "", dict(conversation.memory or {})

    async def get_latest_memory_snapshot(
        self, conversation_id: uuid.UUID
    ) -> MemorySnapshotView | None:
        async with self._factory() as session:
            item = await session.scalar(
                select(ConversationMemorySnapshot)
                .where(ConversationMemorySnapshot.conversation_id == conversation_id)
                .order_by(ConversationMemorySnapshot.version.desc())
                .limit(1)
            )
        if item is None:
            return None
        return MemorySnapshotView(
            version=item.version,
            through_message_id=item.through_message_id,
            summary=item.summary,
            state=dict(item.state or {}),
            source_token_estimate=item.source_token_estimate,
            summary_token_estimate=item.summary_token_estimate,
            created_at=item.created_at,
        )

    async def save_memory_snapshot(
        self,
        conversation_id: uuid.UUID,
        *,
        through_message_id: uuid.UUID | None,
        summary: str,
        state: dict,
        source_token_estimate: int,
        summary_token_estimate: int,
    ) -> MemorySnapshotView:
        async with self._factory() as session, session.begin():
            latest_version = await session.scalar(
                select(func.max(ConversationMemorySnapshot.version)).where(
                    ConversationMemorySnapshot.conversation_id == conversation_id
                )
            )
            item = ConversationMemorySnapshot(
                conversation_id=conversation_id,
                version=(latest_version or 0) + 1,
                through_message_id=through_message_id,
                summary=summary,
                state=state,
                source_token_estimate=source_token_estimate,
                summary_token_estimate=summary_token_estimate,
            )
            session.add(item)
            conversation = await session.get(Conversation, conversation_id)
            if conversation is not None:
                conversation.memory_summary = summary
                conversation.memory = state
                conversation.updated_at = datetime.now(UTC)
            await session.flush()
            return MemorySnapshotView(
                version=item.version,
                through_message_id=item.through_message_id,
                summary=item.summary,
                state=dict(item.state or {}),
                source_token_estimate=item.source_token_estimate,
                summary_token_estimate=item.summary_token_estimate,
                created_at=item.created_at,
            )

    async def save_checkpoint(self, run_id: uuid.UUID, **values: object) -> dict:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            checkpoint = dict(run.checkpoint or {})
            checkpoint.update(values)
            run.checkpoint = checkpoint
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind="checkpoint_saved",
                    message="Durable stage checkpoint saved",
                    data={"keys": sorted(values)},
                )
            )
            return checkpoint

    async def record_event(
        self, run_id: uuid.UUID, kind: str, message: str, *, data: dict | None = None
    ) -> None:
        async with self._factory() as session, session.begin():
            session.add(
                RunEvent(run_id=run_id, kind=kind, message=message, data=data or {})
            )

    async def conversation_has_evidence(self, conversation_id: uuid.UUID) -> bool:
        async with self._factory() as session:
            value = await session.scalar(
                select(Evidence.id)
                .join(ResearchRun, Evidence.run_id == ResearchRun.id)
                .where(ResearchRun.conversation_id == conversation_id)
                .limit(1)
            )
        return value is not None

    async def list_recent_messages(
        self, conversation_id: uuid.UUID, *, limit: int = 8
    ) -> list[ConversationMessageResult]:
        async with self._factory() as session:
            rows = (
                await session.scalars(
                    select(ConversationMessage)
                    .where(ConversationMessage.conversation_id == conversation_id)
                    .order_by(ConversationMessage.created_at.desc())
                    .limit(limit)
                )
            ).all()
        return [
            ConversationMessageResult(
                id=item.id,
                run_id=item.run_id,
                role=item.role,
                content=item.content,
                details=item.details,
                created_at=item.created_at,
            )
            for item in reversed(rows)
        ]

    async def save_assistant_message(
        self,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        content: str,
        *,
        details: dict | None = None,
    ) -> None:
        async with self._factory() as session, session.begin():
            conversation = await session.get(Conversation, conversation_id)
            if conversation is not None:
                conversation.updated_at = datetime.now(UTC)
            session.add(
                ConversationMessage(
                    conversation_id=conversation_id,
                    run_id=run_id,
                    role="assistant",
                    content=content,
                    details=details or {},
                )
            )

    async def cancellation_requested(self, run_id: uuid.UUID) -> bool:
        async with self._factory() as session:
            value = await session.scalar(
                select(ResearchRun.cancel_requested).where(ResearchRun.id == run_id)
            )
        if value is None:
            raise ValueError(f"Research run not found: {run_id}")
        return value

    async def lease_is_owned(self, run_id: uuid.UUID, worker_id: str) -> bool:
        now = datetime.now(UTC)
        async with self._factory() as session:
            value = await session.scalar(
                select(ResearchRun.id).where(
                    ResearchRun.id == run_id,
                    ResearchRun.status == "running",
                    ResearchRun.claimed_by == worker_id,
                    ResearchRun.lease_expires_at > now,
                )
            )
        return value is not None

    async def request_cancel(self, run_id: uuid.UUID) -> RunStatus:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            if run.status in {
                "completed",
                "needs_revision",
                "insufficient_evidence",
                "failed",
                "cancelled",
            }:
                return await self._run_status_in_session(session, run)
            run.cancel_requested = True
            if run.status in {"queued", "retry_wait"}:
                run.status = "cancelled"
                run.phase = "cancelled"
                run.completed_at = datetime.now(UTC)
            session.add(
                RunEvent(
                    run_id=run.id,
                    kind="cancel_requested",
                    message="Cancellation requested",
                    data={},
                )
            )
            if run.status == "cancelled":
                session.add(
                    RunEvent(
                        run_id=run.id,
                        kind="cancelled",
                        message="Queued run cancelled before execution",
                        data={},
                    )
                )
            return await self._run_status_in_session(session, run)

    async def cancel(self, run_id: uuid.UUID) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                return
            run.status = "cancelled"
            run.phase = "cancelled"
            run.completed_at = datetime.now(UTC)
            run.claimed_by = None
            run.lease_expires_at = None
            session.add(RunEvent(run_id=run_id, kind="cancelled", message="Run cancelled", data={}))

    async def schedule_retry(self, run_id: uuid.UUID, error: str, *, delay_seconds: int) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                return
            run.status = "retry_wait"
            run.phase = "retry_wait"
            run.error = error[:8000]
            run.available_at = datetime.now(UTC) + timedelta(seconds=delay_seconds)
            run.claimed_by = None
            run.lease_expires_at = None
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind="run_retry_scheduled",
                    message=f"Retry scheduled in {delay_seconds}s",
                    data={"delay_seconds": delay_seconds, "attempt": run.attempt_count},
                )
            )

    async def get_run_status(self, run_id: uuid.UUID) -> RunStatus:
        async with self._factory() as session:
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            return await self._run_status_in_session(session, run)

    async def list_conversation_run_statuses(
        self, conversation_id: uuid.UUID
    ) -> list[RunStatus]:
        """Return every run in a conversation in chronological order."""
        async with self._factory() as session:
            conversation = await session.get(Conversation, conversation_id)
            if conversation is None:
                raise ValueError(f"Conversation not found: {conversation_id}")
            runs = (
                await session.scalars(
                    select(ResearchRun)
                    .where(ResearchRun.conversation_id == conversation_id)
                    .order_by(ResearchRun.created_at, ResearchRun.id)
                )
            ).all()
            return [await self._run_status_in_session(session, run) for run in runs]

    async def _run_status_in_session(self, session: AsyncSession, run: ResearchRun) -> RunStatus:
        report = await session.scalar(
            select(ReportVersion)
            .where(ReportVersion.run_id == run.id)
            .order_by(ReportVersion.version.desc())
            .limit(1)
        )
        report_path = None
        audit_path = None
        if report is not None:
            directory = f"artifacts/{run.conversation_id}"
            report_path = f"{directory}/report-v{report.version}.md"
            if report.quality_status != "edited":
                audit_path = f"{directory}/report-v{report.version}.audit.json"
        assistant_message = await session.scalar(
            select(ConversationMessage)
            .where(
                ConversationMessage.run_id == run.id,
                ConversationMessage.role == "assistant",
            )
            .order_by(ConversationMessage.created_at.desc())
            .limit(1)
        )
        event_rows = (
            await session.scalars(
                select(RunEvent).where(
                    RunEvent.run_id == run.id,
                    RunEvent.kind.in_(
                        (
                            "network_retry",
                            "structured_output_retry",
                            "writer_citation_retry",
                            "writer_grounding_retry",
                            "model_usage",
                        )
                    ),
                )
            )
        ).all()
        usage_events = [item for item in event_rows if item.kind == "model_usage"]
        return RunStatus(
            conversation_id=run.conversation_id,
            run_id=run.id,
            kind=run.kind,
            query=run.query,
            status=run.status,
            phase=run.phase,
            requested_mode=run.requested_mode,
            resolved_mode=run.resolved_mode,
            contextual_query=run.contextual_query,
            checkpoint=dict(run.checkpoint or {}),
            attempt_count=run.attempt_count,
            max_attempts=run.max_attempts,
            cancel_requested=run.cancel_requested,
            error=run.error,
            created_at=run.created_at,
            started_at=run.started_at,
            completed_at=run.completed_at,
            report_version=report.version if report else None,
            report_path=report_path,
            audit_path=audit_path,
            response_text=assistant_message.content if assistant_message else None,
            quality_status=(
                report.quality_status
                if report is not None
                else (
                    assistant_message.details.get("quality_status") if assistant_message else None
                )
            ),
            quality_warning=(
                report.quality_warning
                if report is not None
                else (
                    assistant_message.details.get("quality_warning") if assistant_message else None
                )
            ),
            retry_counts=RetryCounts(
                network=sum(item.kind == "network_retry" for item in event_rows),
                structured_output=sum(
                    item.kind == "structured_output_retry" for item in event_rows
                ),
                writer_citation=sum(item.kind == "writer_citation_retry" for item in event_rows),
                writer_grounding=sum(
                    item.kind == "writer_grounding_retry" for item in event_rows
                ),
            ),
            usage=UsageCounts(
                requests=sum(int(item.data.get("requests", 0)) for item in usage_events),
                input_tokens=sum(int(item.data.get("input_tokens", 0)) for item in usage_events),
                output_tokens=sum(int(item.data.get("output_tokens", 0)) for item in usage_events),
                total_tokens=sum(int(item.data.get("total_tokens", 0)) for item in usage_events),
            ),
        )

    async def list_conversation_messages(
        self, conversation_id: uuid.UUID
    ) -> list[ConversationMessageResult]:
        async with self._factory() as session:
            conversation = await session.get(Conversation, conversation_id)
            if conversation is None:
                raise ValueError(f"Conversation not found: {conversation_id}")
            rows = (
                await session.scalars(
                    select(ConversationMessage)
                    .where(ConversationMessage.conversation_id == conversation_id)
                    .order_by(ConversationMessage.created_at)
                )
            ).all()
        return [
            ConversationMessageResult(
                id=item.id,
                run_id=item.run_id,
                role=item.role,
                content=item.content,
                details=item.details,
                created_at=item.created_at,
            )
            for item in rows
        ]

    async def list_conversations(self, *, limit: int = 10) -> list[ConversationSummary]:
        async with self._factory() as session:
            conversations = (
                await session.scalars(
                    select(Conversation).order_by(Conversation.updated_at.desc()).limit(limit)
                )
            ).all()
            summaries: list[ConversationSummary] = []
            for conversation in conversations:
                last_message = await session.scalar(
                    select(ConversationMessage.content)
                    .where(ConversationMessage.conversation_id == conversation.id)
                    .order_by(ConversationMessage.created_at.desc())
                    .limit(1)
                )
                message_count = await session.scalar(
                    select(func.count(ConversationMessage.id)).where(
                        ConversationMessage.conversation_id == conversation.id
                    )
                )
                summaries.append(
                    ConversationSummary(
                        conversation_id=conversation.id,
                        title=conversation.title,
                        updated_at=conversation.updated_at,
                        last_message=last_message,
                        message_count=message_count or 0,
                        memory_summary=conversation.memory_summary or "",
                    )
                )
        return summaries

    async def list_run_events(self, run_id: uuid.UUID, after_id: int = 0) -> list[RunEventResult]:
        async with self._factory() as session:
            exists = await session.get(ResearchRun, run_id)
            if exists is None:
                raise ValueError(f"Research run not found: {run_id}")
            rows = (
                await session.scalars(
                    select(RunEvent)
                    .where(RunEvent.run_id == run_id, RunEvent.id > after_id)
                    .order_by(RunEvent.id)
                )
            ).all()
        return [
            RunEventResult(
                id=item.id,
                kind=item.kind,
                message=item.message,
                data=item.data,
                created_at=item.created_at,
            )
            for item in rows
        ]

    async def set_phase(
        self,
        run_id: uuid.UUID,
        phase: str,
        *,
        status: str = "running",
        message: str | None = None,
        data: dict | None = None,
    ) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            run.phase = phase
            run.status = status
            if run.started_at is None and status == "running":
                run.started_at = datetime.now(UTC)
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind=phase,
                    message=message or phase,
                    data=data or {},
                )
            )

    async def save_plan(self, run_id: uuid.UUID, plan: dict) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            run.plan = plan

    async def record_retry(
        self,
        run_id: uuid.UUID,
        retry_type: str,
        stage: str,
        attempt: int,
        error: Exception,
    ) -> None:
        if retry_type not in {"network", "structured_output"}:
            raise ValueError(f"Unknown retry type: {retry_type}")
        async with self._factory() as session, session.begin():
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind=f"{retry_type}_retry",
                    message=f"{stage} retry {attempt}: {type(error).__name__}",
                    data={
                        "retry_type": retry_type,
                        "stage": stage,
                        "attempt": attempt,
                        "error_type": type(error).__name__,
                        "error": str(error)[:2000],
                    },
                )
            )

    async def get_retry_counts(self, run_id: uuid.UUID) -> RetryCounts:
        statement = (
            select(RunEvent.kind, func.count(RunEvent.id))
            .where(
                RunEvent.run_id == run_id,
                RunEvent.kind.in_(
                    (
                        "network_retry",
                        "structured_output_retry",
                        "writer_citation_retry",
                        "writer_grounding_retry",
                    )
                ),
            )
            .group_by(RunEvent.kind)
        )
        async with self._factory() as session:
            rows = (await session.execute(statement)).all()
        counts = {kind: count for kind, count in rows}
        return RetryCounts(
            network=counts.get("network_retry", 0),
            structured_output=counts.get("structured_output_retry", 0),
            writer_citation=counts.get("writer_citation_retry", 0),
            writer_grounding=counts.get("writer_grounding_retry", 0),
        )

    async def record_writer_citation_retry(
        self, run_id: uuid.UUID, stage: str, attempt: int, error: str
    ) -> None:
        async with self._factory() as session, session.begin():
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind="writer_citation_retry",
                    message=f"{stage} citation repair {attempt}",
                    data={"stage": stage, "attempt": attempt, "error": error[:2000]},
                )
            )

    async def record_writer_grounding_retry(
        self, run_id: uuid.UUID, attempt: int, audit: ReportAudit
    ) -> None:
        async with self._factory() as session, session.begin():
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind="writer_grounding_retry",
                    message=f"Writer grounding repair {attempt}",
                    data={
                        "attempt": attempt,
                        "citation_recall": audit.metrics.citation_recall,
                        "citation_support_rate": audit.metrics.citation_support_rate,
                    },
                )
            )

    async def record_model_usage(
        self,
        run_id: uuid.UUID,
        stage: str,
        *,
        requests: int,
        input_tokens: int,
        output_tokens: int,
        total_tokens: int,
    ) -> None:
        async with self._factory() as session, session.begin():
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind="model_usage",
                    message=f"Model usage recorded for {stage}",
                    data={
                        "stage": stage,
                        "requests": requests,
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": total_tokens,
                    },
                )
            )

    async def get_usage_counts(self, run_id: uuid.UUID) -> UsageCounts:
        async with self._factory() as session:
            events = (
                await session.scalars(
                    select(RunEvent).where(
                        RunEvent.run_id == run_id, RunEvent.kind == "model_usage"
                    )
                )
            ).all()
        return UsageCounts(
            requests=sum(int(item.data.get("requests", 0)) for item in events),
            input_tokens=sum(int(item.data.get("input_tokens", 0)) for item in events),
            output_tokens=sum(int(item.data.get("output_tokens", 0)) for item in events),
            total_tokens=sum(int(item.data.get("total_tokens", 0)) for item in events),
        )

    async def save_document_evidence(
        self,
        *,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        document: FetchedDocument,
        query: str,
        document_chunks: list[DocumentChunkData],
        ranked_chunks: list[tuple[int, float]],
    ) -> int:
        async with self._factory() as session, session.begin():
            source = await session.scalar(
                select(Source).where(
                    Source.conversation_id == conversation_id,
                    Source.canonical_url == document.url,
                )
            )
            if source is None:
                source = Source(
                    conversation_id=conversation_id,
                    canonical_url=document.url,
                    title=document.title,
                )
                session.add(source)
                await session.flush()
            elif document.title and source.title != document.title:
                source.title = document.title

            snapshot = await session.scalar(
                select(SourceSnapshot).where(
                    SourceSnapshot.source_id == source.id,
                    SourceSnapshot.content_hash == document.content_hash,
                )
            )
            if snapshot is None:
                snapshot = SourceSnapshot(
                    source_id=source.id,
                    content_type=document.content_type,
                    content_hash=document.content_hash,
                    text=document.text,
                    extraction_metadata=document.extraction_metadata,
                )
                session.add(snapshot)
                await session.flush()
            elif document.extraction_metadata and not snapshot.extraction_metadata:
                snapshot.extraction_metadata = document.extraction_metadata

            chunks_by_ordinal = await _persist_document_chunks(
                session,
                snapshot.id,
                document_chunks,
            )
            await _link_unassigned_evidence_to_chunks(
                session, snapshot.id, chunks_by_ordinal
            )
            inserted = 0
            for ordinal, score in ranked_chunks:
                chunk = chunks_by_ordinal.get(ordinal)
                if chunk is None or chunk.chunk_type != "passage":
                    continue
                existing = await session.scalar(
                    select(Evidence).where(
                        Evidence.run_id == run_id,
                        Evidence.snapshot_id == snapshot.id,
                        Evidence.query == query,
                        or_(
                            Evidence.chunk_id == chunk.id,
                            Evidence.ordinal == chunk.passage_index,
                        ),
                    )
                )
                if existing is None:
                    session.add(
                        Evidence(
                            run_id=run_id,
                            snapshot_id=snapshot.id,
                            chunk_id=chunk.id,
                            query=query,
                            ordinal=chunk.passage_index,
                            # Keep the passage text with the selection while chunk_id
                            # remains the authoritative evidence locator.
                            content=chunk.content,
                            relevance_score=score,
                        )
                    )
                    inserted += 1
                else:
                    if existing.chunk_id is None:
                        existing.chunk_id = chunk.id
                    if not existing.content:
                        existing.content = chunk.content
            await session.flush()
            return inserted

    async def list_evidence(
        self, conversation_id: uuid.UUID, run_id: uuid.UUID | None = None
    ) -> list[EvidenceView]:
        statement = (
            select(Evidence, SourceSnapshot, Source, DocumentChunk)
            .join(SourceSnapshot, Evidence.snapshot_id == SourceSnapshot.id)
            .join(Source, SourceSnapshot.source_id == Source.id)
            .outerjoin(DocumentChunk, Evidence.chunk_id == DocumentChunk.id)
            .where(Source.conversation_id == conversation_id)
            .order_by(Evidence.relevance_score.desc(), Evidence.created_at)
        )
        if run_id is not None:
            statement = statement.where(Evidence.run_id == run_id)
        async with self._factory() as session:
            rows = (await session.execute(statement)).all()
        return [
            EvidenceView(
                evidence_id=evidence.id,
                source_id=source.id,
                title=source.title,
                url=source.canonical_url,
                fetched_at=snapshot.fetched_at,
                content=chunk.content if chunk is not None else evidence.content,
                relevance_score=evidence.relevance_score,
                query=evidence.query,
                ordinal=evidence.ordinal,
                content_type=snapshot.content_type,
                content_hash=(
                    chunk.content_hash if chunk is not None else snapshot.content_hash
                ),
                snapshot_id=snapshot.id,
                chunk_id=chunk.id if chunk is not None else None,
                parent_chunk_id=(chunk.parent_chunk_id if chunk is not None else None),
                chunk_type=chunk.chunk_type if chunk is not None else "passage",
                heading_path=(tuple(chunk.heading_path or []) if chunk is not None else ()),
                sibling_index=chunk.sibling_index if chunk is not None else evidence.ordinal,
                strategy_version=chunk.strategy_version if chunk is not None else "",
            )
            for evidence, snapshot, source, chunk in rows
        ]

    async def list_document_chunks(
        self,
        conversation_id: uuid.UUID,
        *,
        source_ids: set[uuid.UUID] | None = None,
        chunk_types: set[str] | None = None,
    ) -> list[DocumentChunkView]:
        statement = (
            select(DocumentChunk, SourceSnapshot, Source)
            .join(SourceSnapshot, DocumentChunk.snapshot_id == SourceSnapshot.id)
            .join(Source, SourceSnapshot.source_id == Source.id)
            .where(Source.conversation_id == conversation_id)
            .order_by(SourceSnapshot.fetched_at.desc(), DocumentChunk.ordinal)
        )
        if source_ids is not None:
            if not source_ids:
                return []
            statement = statement.where(Source.id.in_(source_ids))
        if chunk_types:
            statement = statement.where(DocumentChunk.chunk_type.in_(chunk_types))
        async with self._factory() as session:
            rows = (await session.execute(statement)).all()
        latest_snapshot_by_source: dict[uuid.UUID, uuid.UUID] = {}
        chunks: list[DocumentChunkView] = []
        for chunk, snapshot, source in rows:
            latest_snapshot_id = latest_snapshot_by_source.setdefault(source.id, snapshot.id)
            if snapshot.id != latest_snapshot_id:
                continue
            chunks.append(
                DocumentChunkView(
                    chunk_id=chunk.id,
                    snapshot_id=snapshot.id,
                    source_id=source.id,
                    title=source.title,
                    url=source.canonical_url,
                    fetched_at=snapshot.fetched_at,
                    ordinal=chunk.ordinal,
                    strategy_version=chunk.strategy_version,
                    chunk_type=chunk.chunk_type,
                    parent_chunk_id=chunk.parent_chunk_id,
                    previous_chunk_id=chunk.previous_chunk_id,
                    next_chunk_id=chunk.next_chunk_id,
                    sibling_index=chunk.sibling_index,
                    passage_index=chunk.passage_index,
                    heading_path=tuple(chunk.heading_path or []),
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    token_estimate=chunk.token_estimate,
                    content_hash=chunk.content_hash,
                    content=chunk.content,
                    content_type=snapshot.content_type,
                )
            )
        return chunks

    async def list_source_documents(
        self,
        conversation_id: uuid.UUID,
        *,
        source_ids: set[uuid.UUID] | None = None,
    ) -> list[SourceDocumentView]:
        statement = (
            select(SourceSnapshot, Source)
            .join(Source, SourceSnapshot.source_id == Source.id)
            .where(Source.conversation_id == conversation_id)
            .order_by(SourceSnapshot.fetched_at.desc())
        )
        if source_ids is not None:
            if not source_ids:
                return []
            statement = statement.where(Source.id.in_(source_ids))
        async with self._factory() as session:
            rows = (await session.execute(statement)).all()
        documents: list[SourceDocumentView] = []
        seen: set[uuid.UUID] = set()
        for snapshot, source in rows:
            if source.id in seen:
                continue
            seen.add(source.id)
            documents.append(
                SourceDocumentView(
                    source_id=source.id,
                    snapshot_id=snapshot.id,
                    title=source.title,
                    url=source.canonical_url,
                    fetched_at=snapshot.fetched_at,
                    text=snapshot.text,
                    content_type=snapshot.content_type,
                    content_hash=snapshot.content_hash,
                )
            )
        return documents

    async def save_report(
        self,
        conversation_id: uuid.UUID,
        run_id: uuid.UUID,
        markdown: str,
        *,
        quality_status: str = "verified",
        quality_warning: str | None = None,
    ) -> ReportVersion:
        async with self._factory() as session, session.begin():
            latest = await session.scalar(
                select(func.max(ReportVersion.version)).where(
                    ReportVersion.conversation_id == conversation_id
                )
            )
            version = (latest or 0) + 1
            report = ReportVersion(
                conversation_id=conversation_id,
                run_id=run_id,
                version=version,
                markdown=markdown,
                quality_status=quality_status,
                quality_warning=quality_warning,
            )
            session.add(report)
            await session.flush()
            for span in _extract_report_spans(markdown):
                session.add(ReportSpan(report_version_id=report.id, **span))
            await session.flush()
            return report

    async def get_latest_report(self, conversation_id: uuid.UUID) -> ReportVersion | None:
        async with self._factory() as session:
            return await session.scalar(
                select(ReportVersion)
                .where(ReportVersion.conversation_id == conversation_id)
                .order_by(ReportVersion.version.desc())
                .limit(1)
            )

    async def get_report_version(
        self,
        conversation_id: uuid.UUID,
        version: int | None = None,
    ) -> ReportVersion:
        statement = select(ReportVersion).where(
            ReportVersion.conversation_id == conversation_id
        )
        if version is not None:
            statement = statement.where(ReportVersion.version == version)
        statement = statement.order_by(ReportVersion.version.desc()).limit(1)
        async with self._factory() as session:
            report = await session.scalar(statement)
        if report is None:
            label = f"version {version}" if version is not None else "latest version"
            raise ValueError(f"Report {label} not found for conversation {conversation_id}")
        return report

    async def get_report_export(
        self,
        report_version_id: uuid.UUID,
        export_format: str,
        template_version: str,
    ) -> ReportExportView | None:
        async with self._factory() as session:
            item = await session.scalar(
                select(ReportExport).where(
                    ReportExport.report_version_id == report_version_id,
                    ReportExport.format == export_format,
                    ReportExport.template_version == template_version,
                )
            )
        return _report_export_view(item) if item is not None else None

    async def save_report_export(
        self,
        report_version_id: uuid.UUID,
        *,
        export_format: str,
        template_version: str,
        content_hash: str,
        artifact_hash: str,
        artifact_path: str,
        byte_size: int,
    ) -> ReportExportView:
        async with self._factory() as session, session.begin():
            now = datetime.now(UTC)
            item = await session.scalar(
                pg_insert(ReportExport)
                .values(
                    report_version_id=report_version_id,
                    format=export_format,
                    template_version=template_version,
                    content_hash=content_hash,
                    artifact_hash=artifact_hash,
                    artifact_path=artifact_path,
                    byte_size=byte_size,
                    updated_at=now,
                )
                .on_conflict_do_update(
                    index_elements=(
                        ReportExport.report_version_id,
                        ReportExport.format,
                        ReportExport.template_version,
                    ),
                    set_={
                        "content_hash": content_hash,
                        "artifact_hash": artifact_hash,
                        "artifact_path": artifact_path,
                        "byte_size": byte_size,
                        "updated_at": now,
                    },
                )
                .returning(ReportExport)
            )
            if item is None:
                raise RuntimeError("Report export upsert returned no row")
            return _report_export_view(item)

    async def list_report_spans(
        self,
        report_version_id: uuid.UUID,
    ) -> list[ReportSpanView]:
        async with self._factory() as session:
            rows = (
                await session.scalars(
                    select(ReportSpan)
                    .where(ReportSpan.report_version_id == report_version_id)
                    .order_by(ReportSpan.ordinal)
                )
            ).all()
        return [
            ReportSpanView(
                span_id=row.id,
                report_version_id=row.report_version_id,
                ordinal=row.ordinal,
                section_heading=row.section_heading,
                span_type=row.span_type,
                char_start=row.char_start,
                char_end=row.char_end,
                text=row.text,
                citations=tuple(row.citations or []),
            )
            for row in rows
        ]

    async def ensure_report_spans(
        self,
        report_version_id: uuid.UUID,
    ) -> list[ReportSpanView]:
        spans = await self.list_report_spans(report_version_id)
        if spans:
            return spans
        async with self._factory() as session, session.begin():
            report = await session.get(ReportVersion, report_version_id)
            if report is None:
                raise ValueError(f"Report version not found: {report_version_id}")
            for span in _extract_report_spans(report.markdown):
                session.add(ReportSpan(report_version_id=report.id, **span))
        return await self.list_report_spans(report_version_id)

    async def list_span_evidence(
        self,
        span_ids: set[uuid.UUID],
    ) -> list[SpanEvidenceView]:
        if not span_ids:
            return []
        statement = (
            select(SectionEvidenceMap, Source, DocumentChunk)
            .join(Source, SectionEvidenceMap.source_id == Source.id)
            .outerjoin(DocumentChunk, SectionEvidenceMap.chunk_id == DocumentChunk.id)
            .where(SectionEvidenceMap.report_span_id.in_(span_ids))
            .order_by(SectionEvidenceMap.relevance_score.desc())
        )
        async with self._factory() as session:
            rows = (await session.execute(statement)).all()
        return [
            SpanEvidenceView(
                span_id=mapping.report_span_id,
                source_id=source.id,
                chunk_id=chunk.id if chunk is not None else None,
                title=source.title,
                url=source.canonical_url,
                content=chunk.content if chunk is not None else "",
                mapping_type=mapping.mapping_type,
                relevance_score=mapping.relevance_score,
            )
            for mapping, source, chunk in rows
        ]

    async def save_report_audit(self, report_version_id: uuid.UUID, audit: ReportAudit) -> None:
        async with self._factory() as session, session.begin():
            source_ids: dict[int, uuid.UUID] = {}
            for item in audit.sources:
                source_ids[item.source_number] = item.source_id
                assessment = await session.get(SourceAssessment, item.source_id)
                if assessment is None:
                    assessment = SourceAssessment(source_id=item.source_id)
                    session.add(assessment)
                assessment.category = item.category
                assessment.quality_score = item.quality_score
                assessment.is_primary = item.is_primary
                assessment.reasons = item.reasons
                assessment.assessed_at = datetime.now(UTC)

            claims: dict[int, Claim] = {}
            for item in audit.claims:
                claim = Claim(
                    report_version_id=report_version_id,
                    ordinal=item.ordinal,
                    text=item.text,
                    citations=item.citations,
                )
                session.add(claim)
                await session.flush()
                claims[item.ordinal] = claim

            for item in audit.citation_checks:
                source_id = source_ids.get(item.source_number)
                claim = claims.get(item.claim_ordinal)
                if source_id is None or claim is None:
                    raise ValueError("Citation audit references an unknown claim or source")
                session.add(
                    CitationVerification(
                        claim_id=claim.id,
                        source_id=source_id,
                        verdict=item.verdict,
                        confidence=item.confidence,
                        rationale=item.rationale,
                    )
                )

            report = await session.get(ReportVersion, report_version_id)
            if report is None:
                raise ValueError(f"Report version not found: {report_version_id}")
            spans = (
                await session.scalars(
                    select(ReportSpan).where(
                        ReportSpan.report_version_id == report_version_id
                    )
                )
            ).all()
            evidence_rows = (
                await session.execute(
                    select(Evidence, Source, DocumentChunk)
                    .join(SourceSnapshot, Evidence.snapshot_id == SourceSnapshot.id)
                    .join(Source, SourceSnapshot.source_id == Source.id)
                    .outerjoin(DocumentChunk, Evidence.chunk_id == DocumentChunk.id)
                    .where(Source.conversation_id == report.conversation_id)
                )
            ).all()
            candidates = [
                (
                    evidence,
                    source,
                    chunk,
                    chunk.content if chunk is not None else evidence.content,
                )
                for evidence, source, chunk in evidence_rows
            ]
            inserted_mappings: set[
                tuple[uuid.UUID, uuid.UUID, uuid.UUID | None, str]
            ] = set()
            for span in spans:
                cited_source_ids = {
                    source_ids[number]
                    for number in (span.citations or [])
                    if number in source_ids
                }
                selected_candidates: list[
                    tuple[Evidence, Source, DocumentChunk | None, str]
                ] = []
                mapping_type = "direct_citation"
                if cited_source_ids:
                    for source_id in cited_source_ids:
                        source_candidates = [
                            item for item in candidates if item[1].id == source_id
                        ]
                        if not source_candidates:
                            continue
                        ranking = rank_chunks(
                            span.text,
                            [item[3] for item in source_candidates],
                            1,
                        )
                        if ranking:
                            selected_candidates.append(
                                source_candidates[ranking[0][0]]
                            )
                elif candidates:
                    mapping_type = "section_retrieval"
                    ranking = rank_chunks(
                        f"{span.section_heading}\n{span.text}",
                        [item[3] for item in candidates],
                        min(8, len(candidates)),
                    )
                    seen_sources: set[uuid.UUID] = set()
                    for ordinal, _content, score in ranking:
                        candidate = candidates[ordinal]
                        if score < 0.12 or candidate[1].id in seen_sources:
                            continue
                        selected_candidates.append(candidate)
                        seen_sources.add(candidate[1].id)
                        if len(selected_candidates) >= 2:
                            break
                for _evidence, source, chunk, content in selected_candidates:
                    score = rank_chunks(span.text, [content], 1)[0][2]
                    key = (
                        span.id,
                        source.id,
                        chunk.id if chunk is not None else None,
                        mapping_type,
                    )
                    if key in inserted_mappings:
                        continue
                    inserted_mappings.add(key)
                    session.add(
                        SectionEvidenceMap(
                            report_version_id=report_version_id,
                            report_span_id=span.id,
                            source_id=source.id,
                            chunk_id=chunk.id if chunk is not None else None,
                            mapping_type=mapping_type,
                            relevance_score=score,
                        )
                    )

    async def complete(self, run_id: uuid.UUID, *, status: str = "completed") -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                raise ValueError(f"Research run not found: {run_id}")
            run.status = status
            run.phase = status
            run.completed_at = datetime.now(UTC)
            run.claimed_by = None
            run.lease_expires_at = None
            session.add(
                RunEvent(
                    run_id=run_id,
                    kind=status,
                    message=(
                        "Research completed"
                        if status == "completed"
                        else (
                            "Draft saved for user revision"
                            if status == "needs_revision"
                            else "More evidence is required"
                        )
                    ),
                    data={},
                )
            )

    async def fail(self, run_id: uuid.UUID, error: str) -> None:
        async with self._factory() as session, session.begin():
            run = await session.get(ResearchRun, run_id)
            if run is None:
                return
            run.status = "failed"
            run.phase = "failed"
            run.error = error[:8000]
            run.completed_at = datetime.now(UTC)
            run.claimed_by = None
            run.lease_expires_at = None
            session.add(RunEvent(run_id=run_id, kind="failed", message=error[:1000], data={}))
