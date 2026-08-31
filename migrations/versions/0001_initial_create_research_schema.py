"""Create research schema

Revision ID: 0001_initial
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "conversations",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("memory_summary", sa.Text(), nullable=False),
        sa.Column("memory", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "conversation_memory_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("through_message_id", sa.Uuid(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("state", sa.JSON(), nullable=False),
        sa.Column("source_token_estimate", sa.Integer(), nullable=False),
        sa.Column("summary_token_estimate", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("conversation_id", "version"),
    )
    op.create_index(
        op.f("ix_conversation_memory_snapshots_conversation_id"),
        "conversation_memory_snapshots",
        ["conversation_id"],
        unique=False,
    )
    op.create_table(
        "research_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(length=30), nullable=False),
        sa.Column("requested_mode", sa.String(length=30), nullable=True),
        sa.Column("resolved_mode", sa.String(length=30), nullable=True),
        sa.Column("contextual_query", sa.Text(), nullable=True),
        sa.Column("status", sa.String(length=30), nullable=False),
        sa.Column("phase", sa.String(length=50), nullable=False),
        sa.Column("plan", sa.JSON(), nullable=True),
        sa.Column("checkpoint", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("attempt_count", sa.Integer(), nullable=False),
        sa.Column("max_attempts", sa.Integer(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("claimed_by", sa.String(length=200), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_research_runs_available_at"), "research_runs", ["available_at"], unique=False
    )
    op.create_index(
        op.f("ix_research_runs_conversation_id"), "research_runs", ["conversation_id"], unique=False
    )
    op.create_index(op.f("ix_research_runs_kind"), "research_runs", ["kind"], unique=False)
    op.create_index(
        op.f("ix_research_runs_lease_expires_at"),
        "research_runs",
        ["lease_expires_at"],
        unique=False,
    )
    op.create_index(op.f("ix_research_runs_status"), "research_runs", ["status"], unique=False)
    op.create_table(
        "sources",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("canonical_url", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("conversation_id", "canonical_url"),
    )
    op.create_index(
        op.f("ix_sources_conversation_id"), "sources", ["conversation_id"], unique=False
    )
    op.create_table(
        "conversation_messages",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=True),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("details", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_conversation_messages_conversation_id"),
        "conversation_messages",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_conversation_messages_run_id"), "conversation_messages", ["run_id"], unique=False
    )
    op.create_table(
        "report_versions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("markdown", sa.Text(), nullable=False),
        sa.Column("quality_status", sa.String(length=30), nullable=False),
        sa.Column("quality_warning", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("conversation_id", "version"),
    )
    op.create_index(
        op.f("ix_report_versions_conversation_id"),
        "report_versions",
        ["conversation_id"],
        unique=False,
    )
    op.create_index(op.f("ix_report_versions_run_id"), "report_versions", ["run_id"], unique=False)
    op.create_table(
        "run_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("kind", sa.String(length=50), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("data", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_run_events_kind"), "run_events", ["kind"], unique=False)
    op.create_index(op.f("ix_run_events_run_id"), "run_events", ["run_id"], unique=False)
    op.create_table(
        "source_assessments",
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("category", sa.String(length=80), nullable=False),
        sa.Column("quality_score", sa.Float(), nullable=False),
        sa.Column("is_primary", sa.Boolean(), nullable=False),
        sa.Column("reasons", sa.JSON(), nullable=False),
        sa.Column("assessed_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("source_id"),
    )
    op.create_table(
        "source_snapshots",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("fetched_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("content_type", sa.String(length=200), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("extraction_metadata", sa.JSON(), nullable=False),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source_id", "content_hash"),
    )
    op.create_index(
        op.f("ix_source_snapshots_source_id"), "source_snapshots", ["source_id"], unique=False
    )
    op.create_table(
        "claims",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("report_version_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("citations", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["report_version_id"], ["report_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("report_version_id", "ordinal"),
    )
    op.create_index(
        op.f("ix_claims_report_version_id"), "claims", ["report_version_id"], unique=False
    )
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("snapshot_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("strategy_version", sa.String(length=80), nullable=False),
        sa.Column("chunk_type", sa.String(length=30), nullable=False),
        sa.Column("parent_chunk_id", sa.Uuid(), nullable=True),
        sa.Column("previous_chunk_id", sa.Uuid(), nullable=True),
        sa.Column("next_chunk_id", sa.Uuid(), nullable=True),
        sa.Column("sibling_index", sa.Integer(), nullable=False),
        sa.Column("passage_index", sa.Integer(), nullable=False),
        sa.Column("heading_path", sa.JSON(), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("token_estimate", sa.Integer(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("metadata", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["next_chunk_id"], ["document_chunks.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["parent_chunk_id"], ["document_chunks.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["previous_chunk_id"], ["document_chunks.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["snapshot_id"], ["source_snapshots.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("snapshot_id", "strategy_version", "ordinal"),
    )
    op.create_index(
        op.f("ix_document_chunks_chunk_type"), "document_chunks", ["chunk_type"], unique=False
    )
    op.create_index(
        op.f("ix_document_chunks_content_hash"), "document_chunks", ["content_hash"], unique=False
    )
    op.create_index(
        op.f("ix_document_chunks_parent_chunk_id"),
        "document_chunks",
        ["parent_chunk_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_document_chunks_snapshot_id"), "document_chunks", ["snapshot_id"], unique=False
    )
    op.create_index(
        op.f("ix_document_chunks_strategy_version"),
        "document_chunks",
        ["strategy_version"],
        unique=False,
    )
    op.create_table(
        "report_exports",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("report_version_id", sa.Uuid(), nullable=False),
        sa.Column("format", sa.String(length=10), nullable=False),
        sa.Column("template_version", sa.String(length=80), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("artifact_hash", sa.String(length=64), nullable=False),
        sa.Column("artifact_path", sa.Text(), nullable=False),
        sa.Column("byte_size", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["report_version_id"], ["report_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("report_version_id", "format", "template_version"),
    )
    op.create_index(
        op.f("ix_report_exports_content_hash"), "report_exports", ["content_hash"], unique=False
    )
    op.create_index(
        op.f("ix_report_exports_report_version_id"),
        "report_exports",
        ["report_version_id"],
        unique=False,
    )
    op.create_table(
        "report_spans",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("report_version_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section_heading", sa.Text(), nullable=False),
        sa.Column("span_type", sa.String(length=30), nullable=False),
        sa.Column("char_start", sa.Integer(), nullable=False),
        sa.Column("char_end", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("citations", sa.JSON(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["report_version_id"], ["report_versions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("report_version_id", "ordinal"),
    )
    op.create_index(
        op.f("ix_report_spans_content_hash"), "report_spans", ["content_hash"], unique=False
    )
    op.create_index(
        op.f("ix_report_spans_report_version_id"),
        "report_spans",
        ["report_version_id"],
        unique=False,
    )
    op.create_table(
        "citation_verifications",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("claim_id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("verdict", sa.String(length=30), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["claim_id"], ["claims.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("claim_id", "source_id"),
    )
    op.create_index(
        op.f("ix_citation_verifications_claim_id"),
        "citation_verifications",
        ["claim_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_citation_verifications_source_id"),
        "citation_verifications",
        ["source_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_citation_verifications_verdict"),
        "citation_verifications",
        ["verdict"],
        unique=False,
    )
    op.create_table(
        "evidence",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("snapshot_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=True),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("relevance_score", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chunk_id"], ["document_chunks.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["run_id"], ["research_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["snapshot_id"], ["source_snapshots.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("run_id", "snapshot_id", "query", "ordinal"),
    )
    op.create_index(op.f("ix_evidence_chunk_id"), "evidence", ["chunk_id"], unique=False)
    op.create_index(op.f("ix_evidence_run_id"), "evidence", ["run_id"], unique=False)
    op.create_index(op.f("ix_evidence_snapshot_id"), "evidence", ["snapshot_id"], unique=False)
    op.create_table(
        "section_evidence_maps",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("report_version_id", sa.Uuid(), nullable=False),
        sa.Column("report_span_id", sa.Uuid(), nullable=False),
        sa.Column("source_id", sa.Uuid(), nullable=False),
        sa.Column("chunk_id", sa.Uuid(), nullable=True),
        sa.Column("mapping_type", sa.String(length=30), nullable=False),
        sa.Column("relevance_score", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["chunk_id"], ["document_chunks.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["report_span_id"], ["report_spans.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["report_version_id"], ["report_versions.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["source_id"], ["sources.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("report_span_id", "source_id", "chunk_id", "mapping_type"),
    )
    op.create_index(
        op.f("ix_section_evidence_maps_chunk_id"),
        "section_evidence_maps",
        ["chunk_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_section_evidence_maps_report_span_id"),
        "section_evidence_maps",
        ["report_span_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_section_evidence_maps_report_version_id"),
        "section_evidence_maps",
        ["report_version_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_section_evidence_maps_source_id"),
        "section_evidence_maps",
        ["source_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_section_evidence_maps_source_id"), table_name="section_evidence_maps")
    op.drop_index(
        op.f("ix_section_evidence_maps_report_version_id"), table_name="section_evidence_maps"
    )
    op.drop_index(
        op.f("ix_section_evidence_maps_report_span_id"), table_name="section_evidence_maps"
    )
    op.drop_index(op.f("ix_section_evidence_maps_chunk_id"), table_name="section_evidence_maps")
    op.drop_table("section_evidence_maps")
    op.drop_index(op.f("ix_evidence_snapshot_id"), table_name="evidence")
    op.drop_index(op.f("ix_evidence_run_id"), table_name="evidence")
    op.drop_index(op.f("ix_evidence_chunk_id"), table_name="evidence")
    op.drop_table("evidence")
    op.drop_index(op.f("ix_citation_verifications_verdict"), table_name="citation_verifications")
    op.drop_index(op.f("ix_citation_verifications_source_id"), table_name="citation_verifications")
    op.drop_index(op.f("ix_citation_verifications_claim_id"), table_name="citation_verifications")
    op.drop_table("citation_verifications")
    op.drop_index(op.f("ix_report_spans_report_version_id"), table_name="report_spans")
    op.drop_index(op.f("ix_report_spans_content_hash"), table_name="report_spans")
    op.drop_table("report_spans")
    op.drop_index(op.f("ix_report_exports_report_version_id"), table_name="report_exports")
    op.drop_index(op.f("ix_report_exports_content_hash"), table_name="report_exports")
    op.drop_table("report_exports")
    op.drop_index(op.f("ix_document_chunks_strategy_version"), table_name="document_chunks")
    op.drop_index(op.f("ix_document_chunks_snapshot_id"), table_name="document_chunks")
    op.drop_index(op.f("ix_document_chunks_parent_chunk_id"), table_name="document_chunks")
    op.drop_index(op.f("ix_document_chunks_content_hash"), table_name="document_chunks")
    op.drop_index(op.f("ix_document_chunks_chunk_type"), table_name="document_chunks")
    op.drop_table("document_chunks")
    op.drop_index(op.f("ix_claims_report_version_id"), table_name="claims")
    op.drop_table("claims")
    op.drop_index(op.f("ix_source_snapshots_source_id"), table_name="source_snapshots")
    op.drop_table("source_snapshots")
    op.drop_table("source_assessments")
    op.drop_index(op.f("ix_run_events_run_id"), table_name="run_events")
    op.drop_index(op.f("ix_run_events_kind"), table_name="run_events")
    op.drop_table("run_events")
    op.drop_index(op.f("ix_report_versions_run_id"), table_name="report_versions")
    op.drop_index(op.f("ix_report_versions_conversation_id"), table_name="report_versions")
    op.drop_table("report_versions")
    op.drop_index(op.f("ix_conversation_messages_run_id"), table_name="conversation_messages")
    op.drop_index(
        op.f("ix_conversation_messages_conversation_id"), table_name="conversation_messages"
    )
    op.drop_table("conversation_messages")
    op.drop_index(op.f("ix_sources_conversation_id"), table_name="sources")
    op.drop_table("sources")
    op.drop_index(op.f("ix_research_runs_status"), table_name="research_runs")
    op.drop_index(op.f("ix_research_runs_lease_expires_at"), table_name="research_runs")
    op.drop_index(op.f("ix_research_runs_kind"), table_name="research_runs")
    op.drop_index(op.f("ix_research_runs_conversation_id"), table_name="research_runs")
    op.drop_index(op.f("ix_research_runs_available_at"), table_name="research_runs")
    op.drop_table("research_runs")
    op.drop_index(
        op.f("ix_conversation_memory_snapshots_conversation_id"),
        table_name="conversation_memory_snapshots",
    )
    op.drop_table("conversation_memory_snapshots")
    op.drop_table("conversations")
