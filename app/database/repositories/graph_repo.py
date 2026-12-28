import logging
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, exists, or_, select
from sqlalchemy.orm import Session, joinedload

from app.core.graph_schema import (
    NODE_TYPES,
    RELATION_TYPES,
    display_name,
    name_key,
    order_edge,
    ordered_name_pair,
)
from app.database.models.document import Document
from app.database.models.graph import (
    GraphBuildWindow,
    GraphEdge,
    GraphErDecision,
    GraphErDecisionDocument,
    GraphNode,
    GraphNodeAlias,
    GraphNodeMention,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CleanupStats:
    edges: int = 0
    mentions: int = 0
    aliases: int = 0
    windows: int = 0
    nodes: int = 0
    decisions: int = 0


class GraphRepository:
    """Data access layer for the course-scoped Knowledge Graph.

    Invariant: every node has a mention, and both ends of an edge have a mention in
    the edge's document. That makes "no mentions left" safe to delete.
    """

    def __init__(self, session: Session) -> None:
        self.session = session

    # --- nodes -------------------------------------------------------------

    def get_node(self, course_id: int, name: str) -> GraphNode | None:
        return self.session.scalar(
            select(GraphNode).where(
                GraphNode.course_id == course_id, GraphNode.name_key == name_key(name)
            )
        )

    def get_node_by_id(self, course_id: int, node_id: int) -> GraphNode | None:
        node = self.session.get(GraphNode, node_id)
        return node if node is not None and node.course_id == course_id else None

    def find_nodes(self, course_id: int, name: str) -> list[GraphNode]:
        """Exact name or alias matches; several when an alias is ambiguous."""
        key = name_key(name)
        by_alias = select(GraphNodeAlias.node_id).where(
            GraphNodeAlias.course_id == course_id, GraphNodeAlias.alias_key == key
        )
        stmt = (
            select(GraphNode)
            .where(
                GraphNode.course_id == course_id,
                or_(GraphNode.name_key == key, GraphNode.id.in_(by_alias)),
            )
            .order_by(GraphNode.id)
        )
        return list(self.session.scalars(stmt).all())

    def list_entity_pages(
        self, course_id: int
    ) -> list[tuple[GraphNode, list[str], set[tuple[int, int]]]]:
        """Every node of a course with its aliases and the (document_id, page) it was seen on."""
        aliases: dict[int, list[str]] = defaultdict(list)
        for node_id, alias in self.session.execute(
            select(GraphNodeAlias.node_id, GraphNodeAlias.alias)
            .where(GraphNodeAlias.course_id == course_id)
        ):
            aliases[node_id].append(alias)
        pages: dict[int, set[tuple[int, int]]] = defaultdict(set)
        for node_id, document_id, page in self.session.execute(
            select(
                GraphNodeMention.node_id,
                GraphNodeMention.source_document_id,
                GraphNodeMention.source_page,
            ).where(GraphNodeMention.course_id == course_id)
        ):
            pages[node_id].add((document_id, page))
        nodes = self.session.scalars(
            select(GraphNode).where(GraphNode.course_id == course_id).order_by(GraphNode.id)
        )
        return [(node, aliases.get(node.id, []), pages.get(node.id, set())) for node in nodes]

    def get_or_create_node(
        self,
        course_id: int,
        node_type: str,
        name: str,
        description: str | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> GraphNode:
        """One node per (course, name key). An existing node keeps its type."""
        if node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {node_type}")
        node = self.get_node(course_id, name)
        if node is not None:
            return node
        node = GraphNode(
            course_id=course_id,
            node_type=node_type,
            canonical_name=display_name(name),
            name_key=name_key(name),
            description=description,
            metadata_json=metadata_json or {},
        )
        self.session.add(node)
        self.session.flush()
        return node

    def add_mention(
        self,
        node: GraphNode,
        source_document_id: int,
        source_page: int,
        surface_name: str,
        proposed_type: str,
        definition: str | None = None,
        section_path: str | None = None,
        evidence: str | None = None,
    ) -> GraphNodeMention:
        surface = display_name(surface_name)
        mention = self.session.scalar(
            select(GraphNodeMention).where(
                GraphNodeMention.node_id == node.id,
                GraphNodeMention.source_document_id == source_document_id,
                GraphNodeMention.source_page == source_page,
                GraphNodeMention.surface_name == surface,
            )
        )
        if mention is None:
            mention = GraphNodeMention(
                course_id=node.course_id,
                node_id=node.id,
                source_document_id=source_document_id,
                source_page=source_page,
                surface_name=surface,
                proposed_type=proposed_type,
                definition=definition,
                section_path=section_path,
                evidence=evidence,
            )
            self.session.add(mention)
            self.session.flush()
        return mention

    def add_alias(
        self, node: GraphNode, alias: str, kind: str, source_document_id: int
    ) -> GraphNodeAlias:
        """Record that this document attests `alias`; each document keeps its own row."""
        key = name_key(alias)
        row = self.session.scalar(
            select(GraphNodeAlias).where(
                GraphNodeAlias.node_id == node.id,
                GraphNodeAlias.alias_key == key,
                GraphNodeAlias.source_document_id == source_document_id,
            )
        )
        if row is None:
            row = GraphNodeAlias(
                course_id=node.course_id,
                node_id=node.id,
                alias=display_name(alias),
                alias_key=key,
                kind=kind,
                source_document_id=source_document_id,
            )
            self.session.add(row)
            self.session.flush()
        return row

    def mark_stale(self, node: GraphNode) -> None:
        """Forget the description and embedding of a node that gained new text."""
        node.description = None
        node.embedding = None
        self.session.flush()

    def get_entities_outside_document(
        self, course_id: int, document_id: int
    ) -> list[tuple[int, str, list[str], GraphNodeMention]]:
        """(node id, name, aliases, first mention) of nodes that other documents mention."""
        mentions = self.session.scalars(
            select(GraphNodeMention)
            .where(
                GraphNodeMention.course_id == course_id,
                GraphNodeMention.source_document_id != document_id,
            )
            .order_by(GraphNodeMention.node_id, GraphNodeMention.id)
        ).all()
        first: dict[int, GraphNodeMention] = {}
        for mention in mentions:
            first.setdefault(mention.node_id, mention)
        aliases: dict[int, list[str]] = {}
        for row in self.session.scalars(
            select(GraphNodeAlias)
            .where(
                GraphNodeAlias.course_id == course_id,
                GraphNodeAlias.source_document_id != document_id,
            )
            .order_by(GraphNodeAlias.id)
        ):
            aliases.setdefault(row.node_id, []).append(row.alias)
        nodes = self.session.scalars(
            select(GraphNode).where(GraphNode.id.in_(first)).order_by(GraphNode.id)
        )
        return [
            (node.id, node.canonical_name, aliases.get(node.id, []), first[node.id])
            for node in nodes
        ]

    def get_undescribed_nodes(self, course_id: int) -> list[GraphNode]:
        stmt = (
            select(GraphNode)
            .where(GraphNode.course_id == course_id, GraphNode.embedding.is_(None))
            .order_by(GraphNode.id)
        )
        return list(self.session.scalars(stmt).all())

    def get_node_lines(self, node_id: int, limit: int = 5) -> list[str]:
        """Source lines that name the node or support one of its edges, without repeats."""
        mentions = self.session.scalars(
            select(GraphNodeMention.evidence)
            .where(GraphNodeMention.node_id == node_id)
            .order_by(GraphNodeMention.id)
        )
        edges = self.session.scalars(
            select(GraphEdge.evidence)
            .where(or_(GraphEdge.source_node_id == node_id, GraphEdge.target_node_id == node_id))
            .order_by(GraphEdge.confidence.desc(), GraphEdge.id)
        )
        return list(dict.fromkeys(line for line in [*mentions, *edges] if line))[:limit]

    def set_description(
        self, node_id: int, description: str | None, embedding: list[float]
    ) -> None:
        node = self.session.get(GraphNode, node_id)
        if node is not None:
            node.description = description
            node.embedding = embedding
            self.session.flush()

    # --- edges -------------------------------------------------------------

    def add_edge(
        self,
        course_id: int,
        source_node_id: int,
        target_node_id: int,
        relationship_type: str,
        evidence: str,
        confidence: float,
        verification: str,
        source_document_id: int,
        source_page: int,
        section_path: str | None = None,
    ) -> GraphEdge:
        """Insert, or keep the more confident of two identical edges on one page."""
        if relationship_type not in RELATION_TYPES:
            raise ValueError(f"Unknown relationship type: {relationship_type}")
        if source_node_id == target_node_id:
            raise ValueError("An edge cannot connect a node to itself")
        source_node_id, target_node_id = order_edge(
            relationship_type, source_node_id, target_node_id
        )
        mentioned = set(
            self.session.scalars(
                select(GraphNodeMention.node_id).where(
                    GraphNodeMention.node_id.in_([source_node_id, target_node_id]),
                    GraphNodeMention.source_document_id == source_document_id,
                )
            )
        )
        if missing := {source_node_id, target_node_id} - mentioned:
            raise ValueError(
                f"Nodes {sorted(missing)} have no mention in document {source_document_id}"
            )

        edge = self.session.scalar(
            select(GraphEdge).where(
                GraphEdge.source_node_id == source_node_id,
                GraphEdge.target_node_id == target_node_id,
                GraphEdge.relationship_type == relationship_type,
                GraphEdge.source_document_id == source_document_id,
                GraphEdge.source_page == source_page,
            )
        )
        if edge is None:
            edge = GraphEdge(
                course_id=course_id,
                source_node_id=source_node_id,
                target_node_id=target_node_id,
                relationship_type=relationship_type,
                source_document_id=source_document_id,
                source_page=source_page,
            )
            self.session.add(edge)
        elif confidence <= edge.confidence:
            return edge
        edge.evidence = evidence
        edge.confidence = confidence
        edge.verification = verification
        edge.section_path = section_path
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

    # --- entity-resolution decisions ---------------------------------------

    def get_er_decision(self, course_id: int, first: str, second: str) -> GraphErDecision | None:
        a, b = ordered_name_pair(first, second)
        return self.session.scalar(
            select(GraphErDecision).where(
                GraphErDecision.course_id == course_id,
                GraphErDecision.name_key_a == a,
                GraphErDecision.name_key_b == b,
            )
        )

    def save_er_decision(
        self,
        course_id: int,
        first: str,
        second: str,
        verdict: str,
        llm_model: str,
        document_ids: Collection[int],
    ) -> GraphErDecision:
        """`document_ids` are the documents whose text the judge was shown."""
        if not document_ids:
            raise ValueError("A merge decision needs at least one supporting document")
        decision = self.get_er_decision(course_id, first, second)
        if decision is None:
            a, b = ordered_name_pair(first, second)
            decision = GraphErDecision(
                course_id=course_id,
                name_key_a=a,
                name_key_b=b,
                verdict=verdict,
                llm_model=llm_model,
            )
            self.session.add(decision)
            self.session.flush()
        elif decision.verdict != verdict:
            # The old support argued for the old verdict
            self.session.execute(
                delete(GraphErDecisionDocument).where(
                    GraphErDecisionDocument.decision_id == decision.id
                )
            )
            decision.verdict = verdict
            decision.llm_model = llm_model
        known = set(
            self.session.scalars(
                select(GraphErDecisionDocument.document_id).where(
                    GraphErDecisionDocument.decision_id == decision.id
                )
            )
        )
        self.session.add_all(
            GraphErDecisionDocument(
                decision_id=decision.id, document_id=document_id, course_id=course_id
            )
            for document_id in set(document_ids) - known
        )
        self.session.flush()
        return decision

    # --- build checkpoints -------------------------------------------------

    def get_window(
        self, document_id: int, window_index: int, extractor_version: str
    ) -> GraphBuildWindow | None:
        return self.session.scalar(
            select(GraphBuildWindow).where(
                GraphBuildWindow.document_id == document_id,
                GraphBuildWindow.window_index == window_index,
                GraphBuildWindow.extractor_version == extractor_version,
            )
        )

    def save_window(
        self,
        course_id: int,
        document_id: int,
        window_index: int,
        extractor_version: str,
        input_hash: str,
        llm_model: str,
        stage: str,
        payload: dict[str, Any],
        error_message: str | None = None,
    ) -> GraphBuildWindow:
        window = self.get_window(document_id, window_index, extractor_version)
        if window is None:
            window = GraphBuildWindow(
                course_id=course_id,
                document_id=document_id,
                window_index=window_index,
                extractor_version=extractor_version,
            )
            self.session.add(window)
        window.input_hash = input_hash
        window.llm_model = llm_model
        window.stage = stage
        window.payload = payload
        window.error_message = error_message
        self.session.flush()
        return window

    # --- cleanup -----------------------------------------------------------

    def remove_document_graph(
        self, document_id: int, keep_windows: bool = False
    ) -> CleanupStats:
        """Remove everything the graph learned from one document.

        Call it before the document's text is replaced or the document is deleted.
        `keep_windows` is for republishing unchanged text: the build checkpoints stay.
        """
        document = self.session.get(Document, document_id)
        if document is None:
            return CleanupStats()
        self.session.flush()

        touched: set[int] = set()
        for column, owner in (
            (GraphNodeMention.node_id, GraphNodeMention.source_document_id),
            (GraphNodeAlias.node_id, GraphNodeAlias.source_document_id),
            (GraphEdge.source_node_id, GraphEdge.source_document_id),
            (GraphEdge.target_node_id, GraphEdge.source_document_id),
        ):
            touched.update(self.session.scalars(select(column).where(owner == document_id)))

        def drop(model: type, owner) -> int:
            return self.session.execute(delete(model).where(owner == document_id)).rowcount

        edges = drop(GraphEdge, GraphEdge.source_document_id)
        mentions = drop(GraphNodeMention, GraphNodeMention.source_document_id)
        aliases = drop(GraphNodeAlias, GraphNodeAlias.source_document_id)
        windows = 0 if keep_windows else drop(GraphBuildWindow, GraphBuildWindow.document_id)
        drop(GraphErDecisionDocument, GraphErDecisionDocument.document_id)

        stats = self.prune_course_graph(document.course_id, touched)
        stats.edges, stats.mentions = edges, mentions
        stats.aliases, stats.windows = aliases, windows
        return stats

    def prune_course_graph(self, course_id: int, touched: Collection[int] = ()) -> CleanupStats:
        """Delete orphan nodes and unsupported decisions; refresh the `touched` survivors."""
        self.session.flush()
        stats = CleanupStats()
        stats.nodes = self.session.execute(
            delete(GraphNode).where(
                GraphNode.course_id == course_id,
                ~exists().where(GraphNodeMention.node_id == GraphNode.id),
            )
        ).rowcount

        if touched:
            taken = set(
                self.session.scalars(
                    select(GraphNode.name_key).where(GraphNode.course_id == course_id)
                )
            )
            survivors = self.session.scalars(
                select(GraphNode)
                .where(GraphNode.course_id == course_id, GraphNode.id.in_(touched))
                .order_by(GraphNode.id)
            ).all()
            for node in survivors:
                self._refresh_node(node, taken)
                self.session.flush()

        stats.decisions = self.session.execute(
            delete(GraphErDecision).where(
                GraphErDecision.course_id == course_id,
                ~exists().where(GraphErDecisionDocument.decision_id == GraphErDecision.id),
            )
        ).rowcount
        live = self._live_keys(course_id)
        for decision in self.session.scalars(
            select(GraphErDecision).where(GraphErDecision.course_id == course_id)
        ).all():
            if decision.name_key_a not in live or decision.name_key_b not in live:
                self.session.delete(decision)
                stats.decisions += 1
        self.session.flush()
        return stats

    def _live_keys(self, course_id: int) -> set[str]:
        """Every name some remaining node, alias or mention still carries."""
        keys = set(
            self.session.scalars(select(GraphNode.name_key).where(GraphNode.course_id == course_id))
        )
        keys.update(
            self.session.scalars(
                select(GraphNodeAlias.alias_key).where(GraphNodeAlias.course_id == course_id)
            )
        )
        keys.update(
            name_key(surface)
            for surface in self.session.scalars(
                select(GraphNodeMention.surface_name).where(GraphNodeMention.course_id == course_id)
            )
        )
        return keys

    def _refresh_node(self, node: GraphNode, taken: set[str]) -> None:
        """Drop content that may come from a removed document; recompute type and name."""
        mentions = self.session.scalars(
            select(GraphNodeMention).where(GraphNodeMention.node_id == node.id)
        ).all()
        node.description = None
        node.embedding = None
        node.metadata_json = {}

        types = Counter(m.proposed_type for m in mentions if m.proposed_type in NODE_TYPES)
        if types and types[node.node_type] < max(types.values()):
            node.node_type = min(types, key=lambda t: (-types[t], t))

        surfaces = Counter(m.surface_name for m in mentions)
        keys: Counter[str] = Counter()
        for surface, count in surfaces.items():
            keys[name_key(surface)] += count
        aliases = self.session.scalars(
            select(GraphNodeAlias.alias_key).where(GraphNodeAlias.node_id == node.id)
        )
        if node.name_key in keys or node.name_key in set(aliases):
            return
        for key in sorted(keys, key=lambda k: (-keys[k], k)):
            if key not in taken:
                taken.discard(node.name_key)
                taken.add(key)
                node.name_key = key
                node.canonical_name = min(
                    (s for s in surfaces if name_key(s) == key), key=lambda s: (-surfaces[s], s)
                )
                return
        # Keeping the old key is safe (still unique); the merge judge can compare the two later
        logger.warning(
            "Node %d keeps the name %r: every surviving name belongs to another node",
            node.id,
            node.canonical_name,
        )
