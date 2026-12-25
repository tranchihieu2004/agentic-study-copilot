"""Flat Pydantic schemas for structured LLM output (kept small for CPU decoding)."""

from typing import Literal

from pydantic import BaseModel, Field


class RouterOutput(BaseModel):
    route: Literal["vector", "graph", "hybrid"]


class BatchGradeOutput(BaseModel):
    relevant_ids: list[int] = Field(max_length=8, description="Numbers of relevant passages")
