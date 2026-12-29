"""agent_config.quick_replies_enabled: the short line said before an answer, on by default as before

Revision ID: f2d8b6c4a1e9
Revises: a7c3e9d1b5f4
Create Date: 2026-12-29 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'f2d8b6c4a1e9'
down_revision: Union[str, None] = 'a7c3e9d1b5f4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        'agent_config', sa.Column('quick_replies_enabled', sa.Boolean(), server_default='true', nullable=False)
    )


def downgrade() -> None:
    op.drop_column('agent_config', 'quick_replies_enabled')
