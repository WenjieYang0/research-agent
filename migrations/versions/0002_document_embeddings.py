"""Persist versioned document embeddings with pgvector.

Revision ID: 0002_document_embeddings
Revises: 0001_initial
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

revision: str = "0002_document_embeddings"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "document_embeddings",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("text_hash", sa.String(64), nullable=False),
        sa.Column("model_name", sa.String(500), nullable=False),
        sa.Column("input_version", sa.String(80), nullable=False),
        sa.Column("dimensions", sa.Integer(), nullable=False),
        sa.Column("embedding", VECTOR(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "text_hash",
            "model_name",
            "input_version",
            name="uq_document_embedding_text_model_input",
        ),
    )
    op.create_index(
        "ix_document_embeddings_text_hash",
        "document_embeddings",
        ["text_hash"],
        unique=False,
    )
    op.create_index(
        "ix_document_embeddings_model_name",
        "document_embeddings",
        ["model_name"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_table("document_embeddings")
