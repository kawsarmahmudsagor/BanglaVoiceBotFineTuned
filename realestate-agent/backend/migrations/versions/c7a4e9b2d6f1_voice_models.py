"""agent_config voice model settings; drop the ElevenLabs/Deepgram/quick-reply columns

Revision ID: c7a4e9b2d6f1
Revises: f1b9c8e2a3d4
Create Date: 2026-12-18 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = 'c7a4e9b2d6f1'
down_revision: Union[str, None] = 'f1b9c8e2a3d4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('agent_config', sa.Column('stt_model', sa.String(length=120), nullable=True))
    op.add_column('agent_config', sa.Column('tts_model', sa.String(length=120), nullable=True))
    op.add_column('agent_config', sa.Column('tts_ref', sa.String(length=255), nullable=True))
    op.add_column('agent_config', sa.Column('tts_fast', sa.Boolean(), nullable=True))
    op.add_column('agent_config', sa.Column('tts_nfe_step', sa.Integer(), nullable=True))
    op.add_column('agent_config', sa.Column('tts_sh_voices', sa.String(length=255), nullable=True))

    for column in (
        'llm_provider',
        'stt_tts_provider',
        'deepgram_tts_model',
        'elevenlabs_voice_id',
        'elevenlabs_tts_model',
        'elevenlabs_stt_model',
        'elevenlabs_stt_language',
        'quick_reply_enabled',
        'quick_fast_answer',
        'quick_filler',
        'quick_reply_model',
    ):
        op.drop_column('agent_config', column)
    # The enum type outlives its column in Postgres.
    op.execute("DROP TYPE stt_tts_provider")


def downgrade() -> None:
    op.execute("CREATE TYPE stt_tts_provider AS ENUM ('elevenlabs', 'openrouter', 'deepgram')")
    op.add_column('agent_config', sa.Column('llm_provider', sa.String(length=32), nullable=True))
    op.add_column(
        'agent_config',
        sa.Column(
            'stt_tts_provider',
            sa.Enum('elevenlabs', 'openrouter', 'deepgram', name='stt_tts_provider', create_type=False),
            nullable=True,
        ),
    )
    op.add_column('agent_config', sa.Column('deepgram_tts_model', sa.String(length=100), nullable=True))
    op.add_column('agent_config', sa.Column('elevenlabs_voice_id', sa.String(length=100), nullable=True))
    op.add_column('agent_config', sa.Column('elevenlabs_tts_model', sa.String(length=100), nullable=True))
    op.add_column('agent_config', sa.Column('elevenlabs_stt_model', sa.String(length=100), nullable=True))
    op.add_column(
        'agent_config',
        sa.Column('elevenlabs_stt_language', sa.String(length=20), server_default='bn', nullable=True),
    )
    op.add_column(
        'agent_config',
        sa.Column('quick_reply_enabled', sa.Boolean(), nullable=False, server_default='false'),
    )
    op.add_column(
        'agent_config',
        sa.Column('quick_fast_answer', sa.Boolean(), nullable=False, server_default='true'),
    )
    op.add_column(
        'agent_config',
        sa.Column('quick_filler', sa.Boolean(), nullable=False, server_default='true'),
    )
    op.add_column('agent_config', sa.Column('quick_reply_model', sa.String(length=255), nullable=True))

    for column in (
        'tts_sh_voices',
        'tts_nfe_step',
        'tts_fast',
        'tts_ref',
        'tts_model',
        'stt_model',
    ):
        op.drop_column('agent_config', column)
