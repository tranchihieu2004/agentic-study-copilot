"""phase3_graph_schema: course-scoped graph, provenance and build checkpoints

Revision ID: b3f1c9a2d7e4
Revises: a1b2c3d4e5f6
Create Date: 2026-12-26

Value lists are written out on purpose: a migration must not change when the app does.
"""
from typing import Sequence, Union

from alembic import context, op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "b3f1c9a2d7e4"
down_revision: Union[str, None] = "a1b2c3d4e5f6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


_NEW_TABLES = (
    "graph_build_windows",
    "graph_er_decision_documents",
    "graph_er_decisions",
    "graph_node_mentions",
    "graph_node_aliases",
)
# (edge column, referenced table, composite constraint name)
_EDGE_FKS = (
    ("source_node_id", "graph_nodes", "fk_edge_source"),
    ("target_node_id", "graph_nodes", "fk_edge_target"),
    ("source_document_id", "documents", "fk_edge_document"),
)


def _course_fk(column: str, table: str, name: str) -> sa.ForeignKeyConstraint:
    """(column, course_id) -> table(id, course_id): no row can cross courses."""
    return sa.ForeignKeyConstraint(
        [column, "course_id"],
        [f"{table}.id", f"{table}.course_id"],
        name=name,
        ondelete="CASCADE",
    )


def upgrade() -> None:
    op.create_unique_constraint("uq_document_id_course", "documents", ["id", "course_id"])

    # graph_nodes: identity becomes (course_id, name_key)
    op.add_column("graph_nodes", sa.Column("course_id", sa.Integer(), nullable=False))
    op.add_column("graph_nodes", sa.Column("name_key", sa.String(255), nullable=False))
    op.add_column("graph_nodes", sa.Column("embedding", Vector(384), nullable=True))
    op.create_foreign_key(
        "fk_node_course", "graph_nodes", "courses", ["course_id"], ["id"], ondelete="CASCADE"
    )
    op.drop_constraint("uq_graph_node_type_name", "graph_nodes", type_="unique")
    op.create_unique_constraint("uq_node_course_key", "graph_nodes", ["course_id", "name_key"])
    op.create_unique_constraint("uq_node_id_course", "graph_nodes", ["id", "course_id"])

    # graph_edges
    op.add_column("graph_edges", sa.Column("course_id", sa.Integer(), nullable=False))
    op.add_column("graph_edges", sa.Column("verification", sa.String(16), nullable=False))
    op.add_column("graph_edges", sa.Column("section_path", sa.String(512), nullable=True))
    for column, table, name in _EDGE_FKS:
        op.drop_constraint(f"graph_edges_{column}_fkey", "graph_edges", type_="foreignkey")
        op.create_foreign_key(
            name,
            "graph_edges",
            table,
            [column, "course_id"],
            ["id", "course_id"],
            ondelete="CASCADE",
        )
    op.create_check_constraint(
        "ck_edge_no_self_loop", "graph_edges", "source_node_id <> target_node_id"
    )
    op.create_check_constraint(
        "ck_edge_verification",
        "graph_edges",
        "verification IN ('supported', 'supported_fuzzy', 'supported_flip', 'unjudged')",
    )
    op.create_check_constraint(
        "ck_edge_relation_lowercase", "graph_edges", "relationship_type = lower(relationship_type)"
    )
    op.create_check_constraint(
        "ck_edge_symmetric_order",
        "graph_edges",
        "relationship_type NOT IN ('contrasts_with', 'trade_off_with', 'related_to') "
        "OR source_node_id < target_node_id",
    )

    op.create_table(
        "graph_node_aliases",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.Column("node_id", sa.Integer(), nullable=False),
        sa.Column("alias", sa.String(255), nullable=False),
        sa.Column("alias_key", sa.String(255), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("source_document_id", sa.Integer(), nullable=False),
        _course_fk("node_id", "graph_nodes", "fk_alias_node"),
        _course_fk("source_document_id", "documents", "fk_alias_document"),
        sa.UniqueConstraint(
            "node_id", "alias_key", "source_document_id", name="uq_alias_node_key_doc"
        ),
        sa.CheckConstraint(
            "kind IN ('surface', 'abbreviation', 'translation', 'synonym')", name="ck_alias_kind"
        ),
    )
    op.create_index(
        "ix_graph_node_aliases_course_key", "graph_node_aliases", ["course_id", "alias_key"]
    )
    op.create_index(
        "ix_graph_node_aliases_source_document_id", "graph_node_aliases", ["source_document_id"]
    )

    op.create_table(
        "graph_node_mentions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.Column("node_id", sa.Integer(), nullable=False),
        sa.Column("source_document_id", sa.Integer(), nullable=False),
        sa.Column("source_page", sa.Integer(), nullable=False),
        sa.Column("section_path", sa.String(512), nullable=True),
        sa.Column("surface_name", sa.String(255), nullable=False),
        sa.Column("proposed_type", sa.String(50), nullable=False),
        sa.Column("definition", sa.Text(), nullable=True),
        sa.Column("evidence", sa.Text(), nullable=True),
        _course_fk("node_id", "graph_nodes", "fk_mention_node"),
        _course_fk("source_document_id", "documents", "fk_mention_document"),
        sa.UniqueConstraint(
            "node_id",
            "source_document_id",
            "source_page",
            "surface_name",
            name="uq_mention_node_doc_page_name",
        ),
    )
    op.create_index(
        "ix_graph_node_mentions_source_document_id", "graph_node_mentions", ["source_document_id"]
    )

    op.create_table(
        "graph_er_decisions",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.Column("name_key_a", sa.String(255), nullable=False),
        sa.Column("name_key_b", sa.String(255), nullable=False),
        sa.Column("verdict", sa.String(8), nullable=False),
        sa.Column("llm_model", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["course_id"], ["courses.id"], name="fk_er_course", ondelete="CASCADE"
        ),
        sa.UniqueConstraint("course_id", "name_key_a", "name_key_b", name="uq_er_course_pair"),
        sa.UniqueConstraint("id", "course_id", name="uq_er_id_course"),
        sa.CheckConstraint("verdict IN ('SAME', 'DISTINCT', 'UNSURE')", name="ck_er_verdict"),
        sa.CheckConstraint(
            'name_key_a COLLATE "C" < name_key_b COLLATE "C"', name="ck_er_pair_order"
        ),
    )

    op.create_table(
        "graph_er_decision_documents",
        sa.Column("decision_id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("decision_id", "document_id"),
        _course_fk("decision_id", "graph_er_decisions", "fk_er_support_decision"),
        _course_fk("document_id", "documents", "fk_er_support_document"),
    )
    op.create_index(
        "ix_graph_er_decision_documents_document_id",
        "graph_er_decision_documents",
        ["document_id"],
    )

    op.create_table(
        "graph_build_windows",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("course_id", sa.Integer(), nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("window_index", sa.Integer(), nullable=False),
        sa.Column("input_hash", sa.String(64), nullable=False),
        sa.Column("extractor_version", sa.String(32), nullable=False),
        sa.Column("llm_model", sa.String(64), nullable=False),
        sa.Column("stage", sa.String(16), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        _course_fk("document_id", "documents", "fk_window_document"),
        sa.UniqueConstraint(
            "document_id", "window_index", "extractor_version", name="uq_window_doc_index_version"
        ),
    )


def downgrade() -> None:
    # The old schema cannot hold course-scoped names, and builds take hours: never drop them silently
    if not context.is_offline_mode():
        for table in ("graph_nodes", "graph_edges", *_NEW_TABLES):
            if op.get_bind().execute(sa.text(f"SELECT EXISTS (SELECT 1 FROM {table})")).scalar():
                raise RuntimeError(
                    f"{table} holds rows. Empty the graph tables yourself before downgrading."
                )

    for table in _NEW_TABLES:
        op.drop_table(table)

    for name in (
        "ck_edge_symmetric_order",
        "ck_edge_relation_lowercase",
        "ck_edge_verification",
        "ck_edge_no_self_loop",
    ):
        op.drop_constraint(name, "graph_edges", type_="check")
    for column, table, name in _EDGE_FKS:
        op.drop_constraint(name, "graph_edges", type_="foreignkey")
        op.create_foreign_key(
            f"graph_edges_{column}_fkey",
            "graph_edges",
            table,
            [column],
            ["id"],
            ondelete="CASCADE",
        )
    for column in ("section_path", "verification", "course_id"):
        op.drop_column("graph_edges", column)

    op.drop_constraint("uq_node_id_course", "graph_nodes", type_="unique")
    op.drop_constraint("uq_node_course_key", "graph_nodes", type_="unique")
    op.create_unique_constraint(
        "uq_graph_node_type_name", "graph_nodes", ["node_type", "canonical_name"]
    )
    op.drop_constraint("fk_node_course", "graph_nodes", type_="foreignkey")
    for column in ("embedding", "name_key", "course_id"):
        op.drop_column("graph_nodes", column)

    op.drop_constraint("uq_document_id_course", "documents", type_="unique")
