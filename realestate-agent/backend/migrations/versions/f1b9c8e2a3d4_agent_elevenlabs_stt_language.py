"""agent_config.elevenlabs_stt_language (bn, en, auto)

Revision ID: f1b9c8e2a3d4
Revises: d4a7b2e1f8c3
Create Date: 2026-10-23 18:15:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'f1b9c8e2a3d4'
down_revision: Union[str, None] = 'd4a7b2e1f8c3'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'agent_config',
        sa.Column('elevenlabs_stt_language', sa.String(length=20), server_default='bn', nullable=True)
    )


def downgrade() -> None:
    op.drop_column('agent_config', 'elevenlabs_stt_language')
