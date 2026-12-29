"""Migration up/down on a scratch database, never the shared test one."""

import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import make_url

from reapp.config import get_settings

_BACKEND = Path(__file__).resolve().parent.parent
_REVISION = "c7a4e9b2d6f1"
_SWITCHES = {"barge_in_enabled", "speaker_filter", "jev_enabled", "quick_line_model",
             "quick_replies_enabled"}
_NEW = {"stt_model", "tts_model", "tts_ref", "tts_fast", "tts_nfe_step", "tts_sh_voices"}
_DROPPED = {
    "llm_provider", "stt_tts_provider", "deepgram_tts_model", "elevenlabs_voice_id",
    "elevenlabs_tts_model", "elevenlabs_stt_model", "elevenlabs_stt_language",
    "quick_reply_enabled", "quick_fast_answer", "quick_filler", "quick_reply_model",
}  # fmt: skip


@pytest.fixture
def scratch_url():
    base = make_url(get_settings().database_url)
    name = f"migtest_{uuid.uuid4().hex[:8]}"
    admin = sa.create_engine(base.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(sa.text(f'create database "{name}"'))
    except sa.exc.DBAPIError as exc:
        admin.dispose()
        pytest.skip(f"can't create a scratch database: {exc.orig}")
    url = base.set(database=name)
    yield url
    with admin.connect() as conn:
        conn.execute(sa.text(f'drop database if exists "{name}" with (force)'))
    admin.dispose()


def _alembic(url, *args: str) -> None:
    env = {**os.environ, "DATABASE_URL": url.render_as_string(hide_password=False)}
    result = subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=_BACKEND, env=env, capture_output=True, text=True,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr


def _state(url) -> tuple[set[str], bool]:
    engine = sa.create_engine(url)
    try:
        columns = {c["name"] for c in sa.inspect(engine).get_columns("agent_config")}
        with engine.connect() as conn:
            enum_exists = bool(
                conn.execute(sa.text("select 1 from pg_type where typname = 'stt_tts_provider'")).scalar()
            )
    finally:
        engine.dispose()
    return columns, enum_exists


def test_migration_up_down(scratch_url):
    _alembic(scratch_url, "upgrade", "head")
    columns, enum_exists = _state(scratch_url)
    assert _NEW | _SWITCHES <= columns
    assert not (_DROPPED & columns)
    assert not enum_exists

    # The old on/off switch keeps its meaning both ways.
    _alembic(scratch_url, "downgrade", "d9e2c5a7b1f4")
    engine = sa.create_engine(scratch_url)
    with engine.begin() as conn:
        assert conn.execute(sa.text("update agent_config set diarization_enabled = false")).rowcount == 1
    _alembic(scratch_url, "upgrade", "head")
    with engine.connect() as conn:
        assert conn.execute(sa.text("select speaker_filter from agent_config")).scalar() == "off"
    engine.dispose()

    _alembic(scratch_url, "downgrade", "f1b9c8e2a3d4")
    columns, enum_exists = _state(scratch_url)
    assert _DROPPED <= columns
    assert not ((_NEW | _SWITCHES) & columns)
    assert enum_exists

    _alembic(scratch_url, "upgrade", _REVISION)
    columns, enum_exists = _state(scratch_url)
    assert _NEW <= columns and not enum_exists
