"""LangGraph PostgreSQL checkpointer (sync) and the Alembic filter for its tables."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver

from app.core.config import get_settings

# Created and migrated by PostgresSaver.setup() (langgraph-checkpoint-postgres 3.3.0),
# so they have no SQLAlchemy models
CHECKPOINT_TABLES = frozenset(
    {"checkpoint_migrations", "checkpoints", "checkpoint_blobs", "checkpoint_writes"}
)


def include_name(name: str | None, type_: str, parent_names: Any) -> bool:
    """Alembic hook: keep autogenerate from proposing to drop the checkpoint tables."""
    return not (type_ == "table" and name in CHECKPOINT_TABLES)


@contextmanager
def postgres_checkpointer() -> Iterator[PostgresSaver]:
    """from_conn_string opens the connection with autocommit and dict rows."""
    with PostgresSaver.from_conn_string(get_settings().psycopg_conninfo) as saver:
        yield saver


def setup_checkpointer() -> None:
    """Create or migrate the checkpoint tables; safe to run again."""
    with postgres_checkpointer() as saver:
        saver.setup()
