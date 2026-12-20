from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.database.models.graph import GraphEdge, GraphNode


class GraphRepository:
    """Data access layer for Knowledge Graph nodes and edges."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def get_or_create_node(
        self,
        node_type: str,
        canonical_name: str,
        description: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> GraphNode:
        stmt = select(GraphNode).where(
            GraphNode.node_type == node_type,
            GraphNode.canonical_name == canonical_name,
        )
        node = self.session.scalar(stmt)
        if node is not None:
            return node
        node = GraphNode(
            node_type=node_type,
            canonical_name=canonical_name,
            description=description,
            metadata_json=metadata_json or {},
        )
        self.session.add(node)
        self.session.flush()
        return node

    def add_edge(
        self,
        source_node_id: int,
        target_node_id: int,
        relationship_type: str,
        evidence: str,
        confidence: float,
        source_document_id: int,
        source_page: int,
    ) -> GraphEdge:
        edge = GraphEdge(
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            relationship_type=relationship_type,
            evidence=evidence,
            confidence=confidence,
            source_document_id=source_document_id,
            source_page=source_page,
        )
        self.session.add(edge)
        self.session.flush()
        return edge

    def get_edges_for_document(self, document_id: int) -> list[GraphEdge]:
        stmt = (
            select(GraphEdge)
            .options(
                joinedload(GraphEdge.source_node),
                joinedload(GraphEdge.target_node),
            )
            .where(GraphEdge.source_document_id == document_id)
        )
        return list(self.session.scalars(stmt).all())
