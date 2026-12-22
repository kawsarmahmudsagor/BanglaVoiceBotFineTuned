"""agent_config switches for interruptions and speaker diarization

Revision ID: d9e2c5a7b1f4
Revises: c7a4e9b2d6f1
Create Date: 2026-12-22 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'd9e2c5a7b1f4'
down_revision: Union[str, None] = 'c7a4e9b2d6f1'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    for column in ('barge_in_enabled', 'diarization_enabled'):
        op.add_column('agent_config', sa.Column(column, sa.Boolean(), server_default='true', nullable=False))


def downgrade() -> None:
    for column in ('diarization_enabled', 'barge_in_enabled'):
        op.drop_column('agent_config', column)
