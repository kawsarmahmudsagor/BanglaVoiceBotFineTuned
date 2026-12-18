"""agent_config.elevenlabs_stt_model (scribe_v2 vs scribe_v2_realtime)

Revision ID: d4a7b2e1f8c3
Revises: b5c9e2a7d3f1
Create Date: 2026-10-23 18:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'd4a7b2e1f8c3'
down_revision: Union[str, None] = 'b5c9e2a7d3f1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('agent_config', sa.Column('elevenlabs_stt_model', sa.String(length=100), nullable=True))


def downgrade() -> None:
    op.drop_column('agent_config', 'elevenlabs_stt_model')
