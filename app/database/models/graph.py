from datetime import datetime, timezone
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.graph_schema import (
    ALIAS_KINDS,
    ER_VERDICTS,
    SYMMETRIC_RELATIONS,
    VERIFICATION_VALUES,
    sql_in,
)
from app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


# Composite foreign keys keep every graph row inside one course
def _node_fk(column: str, name: str) -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        [column, "course_id"],
        ["graph_nodes.id", "graph_nodes.course_id"],
        name=name,
        ondelete="CASCADE",
    )


def _document_fk(column: str, name: str) -> ForeignKeyConstraint:
    return ForeignKeyConstraint(
        [column, "course_id"],
        ["documents.id", "documents.course_id"],
        name=name,
        ondelete="CASCADE",
    )


class GraphNode(Base):
    __tablename__ = "graph_nodes"
    __table_args__ = (
        UniqueConstraint("course_id", "name_key", name="uq_node_course_key"),
        UniqueConstraint("id", "course_id", name="uq_node_id_course"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE", name="fk_node_course"), nullable=False
    )
    node_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    name_key: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(384), nullable=True)


class GraphEdge(Base):
    __tablename__ = "graph_edges"
    __table_args__ = (
        UniqueConstraint(
            "source_node_id",
            "target_node_id",
            "relationship_type",
            "source_document_id",
            "source_page",
            name="uq_graph_edge_source",
        ),
        CheckConstraint(
            "confidence >= 0.0 AND confidence <= 1.0",
            name="ck_edge_confidence_range",
        ),
        CheckConstraint("source_node_id <> target_node_id", name="ck_edge_no_self_loop"),
        CheckConstraint(
            f"verification IN ({sql_in(VERIFICATION_VALUES)})", name="ck_edge_verification"
        ),
        CheckConstraint(
            "relationship_type = lower(relationship_type)", name="ck_edge_relation_lowercase"
        ),
        CheckConstraint(
            f"relationship_type NOT IN ({sql_in(SYMMETRIC_RELATIONS)}) "
            "OR source_node_id < target_node_id",
            name="ck_edge_symmetric_order",
        ),
        _node_fk("source_node_id", "fk_edge_source"),
        _node_fk("target_node_id", "fk_edge_target"),
        _document_fk("source_document_id", "fk_edge_document"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_node_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    target_node_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    relationship_type: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    evidence: Mapped[str] = mapped_column(Text, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    verification: Mapped[str] = mapped_column(String(16), nullable=False)
    source_document_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    source_page: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    source_node: Mapped["GraphNode"] = relationship(
        primaryjoin="GraphNode.id == foreign(GraphEdge.source_node_id)", viewonly=True
    )
    target_node: Mapped["GraphNode"] = relationship(
        primaryjoin="GraphNode.id == foreign(GraphEdge.target_node_id)", viewonly=True
    )


class GraphNodeAlias(Base):
    """Another name of a node, one row per document that attests it."""

    __tablename__ = "graph_node_aliases"
    __table_args__ = (
        UniqueConstraint(
            "node_id", "alias_key", "source_document_id", name="uq_alias_node_key_doc"
        ),
        CheckConstraint(f"kind IN ({sql_in(ALIAS_KINDS)})", name="ck_alias_kind"),
        _node_fk("node_id", "fk_alias_node"),
        _document_fk("source_document_id", "fk_alias_document"),
        Index("ix_graph_node_aliases_course_key", "course_id", "alias_key"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(Integer, nullable=False)
    node_id: Mapped[int] = mapped_column(Integer, nullable=False)
    alias: Mapped[str] = mapped_column(String(255), nullable=False)
    alias_key: Mapped[str] = mapped_column(String(255), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    source_document_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)


class GraphNodeMention(Base):
    """Where a node was seen; a node without any mention is deleted."""

    __tablename__ = "graph_node_mentions"
    __table_args__ = (
        UniqueConstraint(
            "node_id",
            "source_document_id",
            "source_page",
            "surface_name",
            name="uq_mention_node_doc_page_name",
        ),
        _node_fk("node_id", "fk_mention_node"),
        _document_fk("source_document_id", "fk_mention_document"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(Integer, nullable=False)
    node_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source_document_id: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    source_page: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str | None] = mapped_column(String(512), nullable=True)
    surface_name: Mapped[str] = mapped_column(String(255), nullable=False)
    proposed_type: Mapped[str] = mapped_column(String(50), nullable=False)
    definition: Mapped[str | None] = mapped_column(Text, nullable=True)
    evidence: Mapped[str | None] = mapped_column(Text, nullable=True)


class GraphErDecision(Base):
    """The merge judge's verdict on two names of one course."""

    __tablename__ = "graph_er_decisions"
    __table_args__ = (
        UniqueConstraint("course_id", "name_key_a", "name_key_b", name="uq_er_course_pair"),
        UniqueConstraint("id", "course_id", name="uq_er_id_course"),
        CheckConstraint(f"verdict IN ({sql_in(ER_VERDICTS)})", name="ck_er_verdict"),
        # "C" is code-point order, the order Python sorts the pair in
        CheckConstraint(
            'name_key_a COLLATE "C" < name_key_b COLLATE "C"', name="ck_er_pair_order"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(
        ForeignKey("courses.id", ondelete="CASCADE", name="fk_er_course"), nullable=False
    )
    name_key_a: Mapped[str] = mapped_column(String(255), nullable=False)
    name_key_b: Mapped[str] = mapped_column(String(255), nullable=False)
    verdict: Mapped[str] = mapped_column(String(8), nullable=False)
    llm_model: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class GraphErDecisionDocument(Base):
    """A document whose text supports a decision; no support left means no decision."""

    __tablename__ = "graph_er_decision_documents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["decision_id", "course_id"],
            ["graph_er_decisions.id", "graph_er_decisions.course_id"],
            name="fk_er_support_decision",
            ondelete="CASCADE",
        ),
        _document_fk("document_id", "fk_er_support_document"),
    )

    decision_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    course_id: Mapped[int] = mapped_column(Integer, nullable=False)


class GraphBuildWindow(Base):
    """Checkpoint of one extraction window, so an interrupted build can resume."""

    __tablename__ = "graph_build_windows"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "window_index", "extractor_version", name="uq_window_doc_index_version"
        ),
        _document_fk("document_id", "fk_window_document"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    course_id: Mapped[int] = mapped_column(Integer, nullable=False)
    document_id: Mapped[int] = mapped_column(Integer, nullable=False)
    window_index: Mapped[int] = mapped_column(Integer, nullable=False)
    input_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    extractor_version: Mapped[str] = mapped_column(String(32), nullable=False)
    llm_model: Mapped[str] = mapped_column(String(64), nullable=False)
    stage: Mapped[str] = mapped_column(String(16), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow
    )
