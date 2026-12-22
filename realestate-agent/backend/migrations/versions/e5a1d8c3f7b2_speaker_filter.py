"""agent_config.speaker_filter: off, diarization or isolation, in place of the diarization switch

Revision ID: e5a1d8c3f7b2
Revises: d9e2c5a7b1f4
Create Date: 2026-12-22 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'e5a1d8c3f7b2'
down_revision: Union[str, None] = 'd9e2c5a7b1f4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('agent_config', sa.Column('speaker_filter', sa.String(20), server_default='diarization',
                                            nullable=False))
    op.execute("UPDATE agent_config SET speaker_filter = 'off' WHERE NOT diarization_enabled")
    op.drop_column('agent_config', 'diarization_enabled')


def downgrade() -> None:
    op.add_column('agent_config', sa.Column('diarization_enabled', sa.Boolean(), server_default='true',
                                            nullable=False))
    op.execute("UPDATE agent_config SET diarization_enabled = (speaker_filter <> 'off')")
    op.drop_column('agent_config', 'speaker_filter')
