"""Graph constraints, provenance and cleanup against PostgreSQL. Everything is rolled back."""

import unicodedata
import uuid

from sqlalchemy import delete, insert, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.graph_schema import (
    ALIAS_KINDS,
    ER_VERDICTS,
    SYMMETRIC_RELATIONS,
    VERIFICATION_VALUES,
    name_key,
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
from app.database.repositories.course_repo import CourseRepository
from app.database.repositories.document_repo import DocumentRepository
from app.database.repositories.graph_repo import GraphRepository
from app.database.session import get_db_session

FAILED: list[str] = []


def check(label: str, ok: bool) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {label}")
    if not ok:
        FAILED.append(label)


def violates(session: Session, constraint: str, label: str, statement) -> None:
    """The statement must fail, and on the named constraint."""
    try:
        with session.begin_nested():
            session.execute(statement)
    except IntegrityError as exc:
        check(f"{label} [{constraint}]", exc.orig.diag.constraint_name == constraint)
        return
    check(f"{label} [{constraint}]", False)


def rejects(label: str, fn) -> None:
    try:
        fn()
    except ValueError:
        check(label, True)
    else:
        check(label, False)


def new_course(session: Session) -> int:
    code = f"ZZ_GRAPH_{uuid.uuid4().hex[:8]}"
    return CourseRepository(session).get_or_create(code=code, name=code).id


def new_document(session: Session, course_id: int) -> int:
    name = f"{uuid.uuid4().hex}.md"
    return DocumentRepository(session).create_document(course_id, name, name, "md", name[:32]).id


def seen(repo: GraphRepository, course_id: int, name: str, document_id: int,
         kind: str = "concept") -> GraphNode:
    """A node together with the mention that keeps it alive."""
    node = repo.get_or_create_node(course_id, kind, name)
    repo.add_mention(node, document_id, 1, name, kind)
    return node


def edge_values(course_id: int, source: int, target: int, document_id: int, **changes) -> dict:
    return {
        "course_id": course_id, "source_node_id": source, "target_node_id": target,
        "relationship_type": "uses", "evidence": "evidence", "confidence": 0.5,
        "verification": "supported", "source_document_id": document_id, "source_page": 9,
        **changes,
    }


def test_constraints(session: Session) -> None:
    repo = GraphRepository(session)
    a, b = new_course(session), new_course(session)
    doc_a, doc_b = new_document(session, a), new_document(session, b)

    tree_a, tree_b = seen(repo, a, "Tree", doc_a), seen(repo, b, "Tree", doc_b)
    check("the same name in two courses is two nodes", tree_a.id != tree_b.id)
    queue = seen(repo, a, "Hàng đợi", doc_a)
    decomposed = unicodedata.normalize("NFD", "Hàng  Đợi")
    check("an NFD spelling finds the NFC node",
          decomposed != "Hàng  Đợi"
          and repo.get_or_create_node(a, "concept", decomposed).id == queue.id)
    violates(session, "uq_node_course_key", "one node per course and name key",
             insert(GraphNode).values(course_id=a, node_type="concept", canonical_name="TREE",
                                      name_key="tree", metadata_json={}))

    violates(session, "fk_edge_target", "an edge cannot reach another course's node",
             insert(GraphEdge).values(edge_values(a, tree_a.id, tree_b.id, doc_a)))
    violates(session, "fk_edge_document", "an edge cannot cite another course's document",
             insert(GraphEdge).values(edge_values(a, tree_a.id, queue.id, doc_b)))
    violates(session, "fk_mention_node", "a mention cannot cross courses",
             insert(GraphNodeMention).values(course_id=b, node_id=tree_a.id,
                                             source_document_id=doc_b, source_page=1,
                                             surface_name="Tree", proposed_type="concept"))
    violates(session, "fk_alias_document", "an alias cannot cite another course's document",
             insert(GraphNodeAlias).values(course_id=a, node_id=tree_a.id, alias="cây",
                                           alias_key="cây", kind="translation",
                                           source_document_id=doc_b))

    low, high = sorted((tree_a.id, queue.id))

    def add(source: int, target: int, relation: str, confidence: float = 0.5,
            evidence: str = "evidence") -> GraphEdge:
        return repo.add_edge(a, source, target, relation, evidence, confidence,
                             "supported", doc_a, 1)

    first, second = add(high, low, "related_to"), add(low, high, "related_to")
    check("(B, A) and (A, B) of a symmetric relation are one row, low id first",
          first.id == second.id and (first.source_node_id, first.target_node_id) == (low, high))
    check("a directed relation keeps its direction", add(high, low, "causes").source_node_id == high)
    edge = add(low, high, "uses", 0.6, "weak")
    check("a repeat keeps the more confident evidence",
          add(low, high, "uses", 0.4, "weaker").evidence == "weak"
          and add(low, high, "uses", 0.9, "strong").evidence == "strong"
          and edge.confidence == 0.9)

    for constraint, label, values in (
        ("ck_edge_symmetric_order", "a symmetric edge stored high id first is rejected",
         edge_values(a, high, low, doc_a, relationship_type="contrasts_with")),
        ("ck_edge_relation_lowercase", "an uppercase relation cannot bypass the order rule",
         edge_values(a, high, low, doc_a, relationship_type="RELATED_TO")),
        ("ck_edge_no_self_loop", "a self-loop is rejected", edge_values(a, low, low, doc_a)),
        ("ck_edge_verification", "an unknown verification value is rejected",
         edge_values(a, low, high, doc_a, verification="rejected")),
    ):
        violates(session, constraint, label, insert(GraphEdge).values(values))

    rejects("the repository refuses a self-loop", lambda: add(low, low, "uses"))
    rejects("the repository refuses an unknown relation", lambda: add(low, high, "likes"))
    rejects("the repository refuses an unknown node type",
            lambda: repo.get_or_create_node(a, "Algorithm", "Quicksort"))
    unmentioned = repo.get_or_create_node(a, "concept", "Orphan")
    rejects("an edge needs a mention of both ends in its document",
            lambda: add(low, unmentioned.id, "uses"))

    repo.save_er_decision(a, "đệ quy", "Zeta", "DISTINCT", "fake", [doc_a])
    check("the database default collation disagrees with Python here",
          session.scalar(text("SELECT 'zeta' < 'đệ quy'")) is False and "zeta" < "đệ quy")
    check("so the pair order constraint uses COLLATE \"C\", and either order finds it",
          repo.get_er_decision(a, "Zeta", "đệ quy").name_key_a == "zeta")
    violates(session, "ck_er_pair_order", "a reversed name pair is rejected",
             insert(GraphErDecision).values(course_id=a, name_key_a="đệ quy", name_key_b="alpha",
                                            verdict="SAME", llm_model="fake"))
    decision = repo.get_er_decision(a, "Zeta", "đệ quy")
    violates(session, "fk_er_support_document", "a decision cannot rest on another course's text",
             insert(GraphErDecisionDocument).values(decision_id=decision.id,
                                                    document_id=doc_b, course_id=a))
    rejects("a decision needs a supporting document",
            lambda: repo.save_er_decision(a, "x", "y", "SAME", "fake", []))

    for constraint, values in (
        ("ck_edge_verification", VERIFICATION_VALUES),
        ("ck_edge_symmetric_order", SYMMETRIC_RELATIONS),
        ("ck_alias_kind", ALIAS_KINDS),
        ("ck_er_verdict", ER_VERDICTS),
    ):
        definition = session.scalar(
            text("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = :name"),
            {"name": constraint},
        )
        check(f"{constraint} lists every value the app knows",
              all(f"'{value}'" in definition for value in values))


def test_cleanup(session: Session) -> None:
    repo = GraphRepository(session)
    course = new_course(session)
    old, kept = new_document(session, course), new_document(session, course)
    full_name = "Synthetic Minority Over-sampling Technique"

    shared = seen(repo, course, "Oversampling", old, "method")
    repo.add_mention(shared, kept, 2, "Oversampling", "method")
    repo.add_alias(shared, "tăng mẫu", "translation", old)
    repo.add_alias(shared, "tăng mẫu", "translation", kept)
    repo.add_alias(shared, "over-sampling", "synonym", old)
    gone = seen(repo, course, "Tomek links", old)
    renamed = seen(repo, course, "SMOTE", old)
    repo.add_mention(renamed, kept, 3, full_name, "method")
    collides = seen(repo, course, "PR", old, "measure")
    repo.add_mention(collides, kept, 4, "Recall", "measure")
    untouched = seen(repo, course, "Recall", kept, "measure")
    for node in (shared, renamed, collides, untouched):
        node.description, node.embedding = "may quote either document", [0.1] * 384
    session.flush()

    repo.add_edge(course, shared.id, gone.id, "uses", "old only", 0.9, "supported", old, 1)
    repo.add_edge(course, shared.id, renamed.id, "uses", "kept", 0.9, "supported", kept, 3)
    for first, second, support in (
        ("Oversampling", full_name, [old]),  # only the old document supports it
        ("Oversampling", "Recall", [old, kept]),  # still supported, both names remain
        ("Oversampling", "Tomek links", [old, kept]),  # names a removed node
        ("Recall", "SMOTE", [kept]),  # "SMOTE" no longer appears anywhere
    ):
        repo.save_er_decision(course, first, second, "DISTINCT", "fake", support)
    for document_id in (old, kept):
        repo.save_window(course, document_id, 0, "v0", "0" * 64, "fake", "done", {"text": "x"})

    ids = {n: node.id for n, node in
           (("shared", shared), ("gone", gone), ("renamed", renamed),
            ("collides", collides), ("untouched", untouched))}
    stats = repo.remove_document_graph(old)
    session.expire_all()
    node = {name: session.get(GraphNode, node_id) for name, node_id in ids.items()}

    def rows(column, owner):
        return list(session.scalars(select(column).where(owner == course).order_by(column)))

    check(f"cleanup counts: {stats}",
          (stats.edges, stats.mentions, stats.aliases, stats.windows, stats.nodes, stats.decisions)
          == (1, 4, 2, 1, 1, 3))
    check("a node seen only in the removed document is gone, shared ones survive",
          node["gone"] is None and all(node[n] for n in ids if n != "gone"))
    check("an alias also attested elsewhere survives; the others are gone",
          [n.id for n in repo.find_nodes(course, "tăng mẫu")] == [ids["shared"]]
          and repo.find_nodes(course, "over-sampling") == []
          and rows(GraphNodeAlias.source_document_id, GraphNodeAlias.course_id) == [kept])
    check("only the other document's edge and checkpoint remain",
          rows(GraphEdge.source_document_id, GraphEdge.course_id) == [kept]
          and rows(GraphBuildWindow.document_id, GraphBuildWindow.course_id) == [kept])
    check("touched survivors lose descriptions and embeddings",
          all(node[n].description is None and node[n].embedding is None
              for n in ("shared", "renamed", "collides")))
    check("an untouched node keeps them",
          node["untouched"].description is not None and node["untouched"].embedding is not None)
    check("a node takes a surviving name and type",
          node["renamed"].name_key == name_key(full_name)
          and node["renamed"].canonical_name == full_name and node["renamed"].node_type == "method")
    check("a name collision keeps the old key instead of failing",
          node["collides"].name_key == "pr" and node["untouched"].name_key == "recall")
    pairs = [(d.name_key_a, d.name_key_b) for d in session.scalars(
        select(GraphErDecision).where(GraphErDecision.course_id == course))]
    check("only the decision with surviving names and support remains",
          pairs == [("oversampling", "recall")])
    check("its support no longer lists the removed document",
          rows(GraphErDecisionDocument.document_id, GraphErDecisionDocument.course_id) == [kept])

    session.execute(delete(Document).where(Document.id == kept))  # raw delete: cascades only
    stats = repo.prune_course_graph(course)
    check("after a raw document delete, pruning leaves no node, alias or decision",
          stats.nodes == 4 and stats.decisions == 1
          and rows(GraphNode.id, GraphNode.course_id) == []
          and rows(GraphNodeAlias.id, GraphNodeAlias.course_id) == []
          and rows(GraphEdge.id, GraphEdge.course_id) == []
          and rows(GraphErDecision.id, GraphErDecision.course_id) == [])


def main() -> None:
    with get_db_session() as session:
        try:
            test_constraints(session)
            test_cleanup(session)
        finally:
            session.rollback()  # nothing this script writes is kept
    if FAILED:
        raise SystemExit(f"{len(FAILED)} check(s) FAILED")
    print("Graph database verification PASSED.")


if __name__ == "__main__":
    main()
