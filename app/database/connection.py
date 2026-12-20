from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from app.core.config import get_settings


def create_db_engine() -> Engine:
    """Create SQLAlchemy engine for PostgreSQL."""
    settings = get_settings()
    return create_engine(
        settings.database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        echo=False,
    )


engine: Engine = create_db_engine()


def verify_postgres_and_pgvector() -> dict[str, str]:
    """Verify PostgreSQL connectivity and ensure pgvector extension is enabled."""
    with engine.begin() as conn:
        version_row = conn.execute(text("SELECT version();")).fetchone()
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        ext_row = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector';")
        ).fetchone()

    return {
        "postgres_version": str(version_row[0]) if version_row else "unknown",
        "pgvector_version": str(ext_row[0]) if ext_row else "not_installed",
    }
