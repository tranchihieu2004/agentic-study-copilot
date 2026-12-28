"""Flat Pydantic schemas for structured LLM output (kept small for CPU decoding)."""

from typing import Literal

from pydantic import BaseModel, Field, create_model

from app.core.graph_schema import (
    ER_VERDICTS,
    EXTRACTION_RELATIONS,
    EXTRACTION_ROLES,
    JUDGE_VERDICTS,
    LIST_CAP,
    MAX_QUOTE_CHARS,
    MAX_TERM_CHARS,
)


class RouterOutput(BaseModel):
    route: Literal["vector", "graph", "hybrid"]


class BatchGradeOutput(BaseModel):
    relevant_ids: list[int] = Field(max_length=8, description="Numbers of relevant passages")


class PassageScore(BaseModel):
    score: Literal[0, 1, 2, 3]


# --- graph build -----------------------------------------------------------
# Class names become titles in the schema shown to the model: the tested prompts include them


class JudgeOutput(BaseModel):
    verdict: Literal[JUDGE_VERDICTS]


class MergeOutput(BaseModel):
    verdict: Literal[ER_VERDICTS]


class DescriptionOutput(BaseModel):
    description: str = Field(min_length=1, max_length=360)


def names_schema() -> type[BaseModel]:
    term = create_model(
        "Term",
        name=(str, Field(min_length=1, max_length=MAX_TERM_CHARS)),
        role=(Literal[EXTRACTION_ROLES], ...),
    )
    return create_model("Terms", terms=(list[term], Field(max_length=LIST_CAP)))


def relations_schema(tag: str, names: tuple[str, ...]) -> type[BaseModel]:
    """Relations of one segment; both ends can only be one of `names` (grammar-safe)."""
    relation = create_model(
        "Relation",
        segment_tag=(Literal[tag], ...),
        evidence=(str, Field(min_length=1, max_length=MAX_QUOTE_CHARS)),
        source=(Literal[names], ...),
        relation=(Literal[EXTRACTION_RELATIONS], ...),
        target=(Literal[names], ...),
    )
    return create_model("Relations", relations=(list[relation], Field(max_length=LIST_CAP)))


def refinements_schema(phrases: tuple[str, ...]) -> type[BaseModel]:
    """Short terms taken out of clause-like phrases; `from` can only be one of them."""
    fields = {
        "from": (Literal[phrases], ...),
        "term": (str, Field(min_length=1, max_length=MAX_TERM_CHARS)),
    }
    refinement = create_model("Refinement", **fields)
    return create_model(
        "Refinements", refinements=(list[refinement], Field(max_length=LIST_CAP))
    )
