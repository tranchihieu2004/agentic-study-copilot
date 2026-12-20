"""add_check_constraints

Revision ID: a1b2c3d4e5f6
Revises: 98c6c5305d46
Create Date: 2026-12-21 00:16:00.000000

"""
from typing import Sequence, Union

from alembic import op


# revision identifiers, used by Alembic.
revision: str = 'a1b2c3d4e5f6'
down_revision: Union[str, None] = '98c6c5305d46'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_check_constraint(
        'ck_chunk_content_type',
        'chunks',
        "content_type IN ('text', 'heading', 'list', 'table', 'code', 'diagram_ocr')",
    )
    op.create_check_constraint(
        'ck_ingestion_status',
        'ingestion_metadata',
        "status IN ('pending', 'processing', 'completed', 'failed')",
    )
    op.create_check_constraint(
        'ck_edge_confidence_range',
        'graph_edges',
        'confidence >= 0.0 AND confidence <= 1.0',
    )
    op.create_check_constraint(
        'ck_message_role',
        'messages',
        "role IN ('user', 'assistant', 'system', 'tool')",
    )


def downgrade() -> None:
    op.drop_constraint('ck_message_role', 'messages', type_='check')
    op.drop_constraint('ck_edge_confidence_range', 'graph_edges', type_='check')
    op.drop_constraint('ck_ingestion_status', 'ingestion_metadata', type_='check')
    op.drop_constraint('ck_chunk_content_type', 'chunks', type_='check')
