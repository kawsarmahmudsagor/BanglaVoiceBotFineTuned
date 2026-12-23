"""agent_config.jev_enabled and quick_line_model: the Jev pipeline (early lookups, model-written quick lines), off by default

Revision ID: a7c3e9d1b5f4
Revises: e5a1d8c3f7b2
Create Date: 2026-12-23 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'a7c3e9d1b5f4'
down_revision: Union[str, None] = 'e5a1d8c3f7b2'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('agent_config', sa.Column('jev_enabled', sa.Boolean(), server_default='false', nullable=False))
    op.add_column('agent_config', sa.Column('quick_line_model', sa.String(120), nullable=True))


def downgrade() -> None:
    op.drop_column('agent_config', 'quick_line_model')
    op.drop_column('agent_config', 'jev_enabled')
