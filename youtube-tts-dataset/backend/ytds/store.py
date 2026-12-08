"""Thread-safe SQLite store for datasets, videos, stages, clips and settings."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from ytds.config import Thresholds

Stage = Literal[
    "download", "cut", "separate", "pieces", "transcribe_a", "transcribe_b", "punctuate_pieces",
    "group", "quality", "select", "punctuate",
    "parse", "generate", "prepare", "check", "transliterate",  # ElevenLabs TTS batches
    "segment", "transcribe", "fallback",  # legacy: old marks still type-check
]
VideoStatus = Literal["fetching", "awaiting_cut", "queued", "running", "done", "failed", "skipped", "paused"]
ClipStatus = Literal[
    "dropped", "auto", "flagged", "needs_review", "pending_llm", "approved", "rejected"
]
TextSource = Literal["stt", "translated"]
DropReason = Literal["length", "dnsmos", "other_speaker", "bad_stt"]

VIDEO_COLS = (
    "url", "title", "channel", "upload_date", "duration_s", "license", "status", "error", "warning",
    "origin", "source", "cuts", "media", "model_a", "model_b", "removed",
    "side", "credit_cap", "chars_used", "stability", "pilot", "pause_reason", "parent",
)
CLIP_COLS = (
    "video_id", "idx", "start_s", "end_s", "dnsmos", "speaker_sim", "drop_reason", "text_a",
    "text_b", "cer", "text_en", "text_translated", "text_final", "text_source", "status", "no_punct",
    "flag", "text_pick", "score_a", "score_b", "range_idx",
    "cut_from_start_s", "cut_from_end_s", "cut_from_text",
    "text_src", "text_auto", "context_prev", "conv", "turn", "gen_state", "gen_error", "checked",
)
TAKE_UPDATE_COLS = ("wav_file", "scribe_text", "cer")
PIECE_COLS = (
    "range_idx", "start_s", "end_s", "text_a", "text_b", "a_tokens", "a_compression", "a_retry_failed",
    "text", "broken", "no_punct", "stt_source", "words",
)
STT_PROVIDERS = ("local", "elevenlabs")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets(
  id TEXT PRIMARY KEY, name TEXT UNIQUE, speaker TEXT, created REAL);
CREATE TABLE IF NOT EXISTS videos(
  dataset_id TEXT, id TEXT, url TEXT, title TEXT, channel TEXT, upload_date TEXT,
  duration_s REAL, license TEXT, status TEXT DEFAULT 'queued', error TEXT, warning TEXT,
  origin TEXT, source TEXT, cuts TEXT, media TEXT, model_a TEXT, model_b TEXT, removed TEXT,
  PRIMARY KEY(dataset_id, id));
CREATE TABLE IF NOT EXISTS stages(
  dataset_id TEXT, video_id TEXT, stage TEXT, done INTEGER, updated REAL,
  PRIMARY KEY(dataset_id, video_id, stage));
CREATE TABLE IF NOT EXISTS clips(
  dataset_id TEXT, id TEXT, video_id TEXT, idx INTEGER, start_s REAL, end_s REAL,
  dnsmos REAL, speaker_sim REAL, drop_reason TEXT, text_a TEXT, text_b TEXT, cer REAL,
  text_en TEXT, text_translated TEXT, text_final TEXT, text_source TEXT, status TEXT,
  no_punct INTEGER DEFAULT 0,
  flag TEXT, text_pick TEXT, score_a REAL, score_b REAL, range_idx INTEGER,
  cut_from_start_s REAL, cut_from_end_s REAL, cut_from_text TEXT,
  PRIMARY KEY(dataset_id, id));
CREATE TABLE IF NOT EXISTS pieces(
  dataset_id TEXT, video_id TEXT, idx INTEGER, range_idx INTEGER, start_s REAL, end_s REAL,
  text_a TEXT, text_b TEXT, a_tokens INTEGER, a_compression REAL, a_retry_failed INTEGER DEFAULT 0,
  text TEXT, broken INTEGER DEFAULT 0, no_punct INTEGER DEFAULT 0, stt_source TEXT, words TEXT,
  PRIMARY KEY(dataset_id, video_id, idx));
CREATE TABLE IF NOT EXISTS takes(
  dataset_id TEXT, clip_id TEXT, take INTEGER, seed INTEGER, raw_file TEXT, wav_file TEXT, fmt TEXT,
  scribe_text TEXT, cer REAL, chars INTEGER, chosen INTEGER DEFAULT 0, created REAL,
  PRIMARY KEY(dataset_id, clip_id, take));
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
"""


_NEW_VIDEO_COLS = (
    ("origin", "TEXT"), ("source", "TEXT"), ("cuts", "TEXT"), ("media", "TEXT"),
    ("model_a", "TEXT"), ("model_b", "TEXT"), ("removed", "TEXT"),
    # ElevenLabs TTS batches (spec 2026-12-08)
    ("side", "TEXT"), ("credit_cap", "INTEGER"), ("chars_used", "INTEGER DEFAULT 0"), ("stability", "REAL"),
    ("pilot", "INTEGER DEFAULT 0"), ("pause_reason", "TEXT"), ("parent", "TEXT"),
)
_NEW_DATASET_COLS = (
    ("kind", "TEXT DEFAULT 'youtube'"), ("voice_id", "TEXT"), ("voice_name", "TEXT"), ("tts_model", "TEXT"),
)
_NEW_PIECE_COLS = (
    ("stt_source", "TEXT"),  # "elevenlabs", or NULL for the local models
    ("words", "TEXT"),  # JSON [{text, start, end}] of a Scribe piece (spec 2026-12-03 sentence split)
)


def _piece_in(fields: dict) -> dict:
    """`words` is stored as JSON."""
    if isinstance(fields.get("words"), list):
        return {**fields, "words": json.dumps(fields["words"], ensure_ascii=False)}
    return fields


def _piece_out(row: dict) -> dict:
    if row.get("words"):
        row["words"] = json.loads(row["words"])
    return row
_NEW_CLIP_COLS = (
    ("flag", "TEXT"), ("text_pick", "TEXT"), ("score_a", "REAL"), ("score_b", "REAL"), ("range_idx", "INTEGER"),
    # span and text before the first trim in review (spec 2026-12-03 review trim)
    ("cut_from_start_s", "REAL"), ("cut_from_end_s", "REAL"), ("cut_from_text", "TEXT"),
    # ElevenLabs TTS batches (spec 2026-12-08)
    ("text_src", "TEXT"), ("text_auto", "TEXT"), ("context_prev", "TEXT"), ("conv", "TEXT"), ("turn", "INTEGER"),
    ("gen_state", "TEXT"), ("gen_error", "TEXT"), ("checked", "INTEGER"),
)


def _check(fields: dict[str, Any], allowed: tuple[str, ...]) -> None:
    bad = [k for k in fields if k not in allowed]
    if bad:
        raise ValueError(f"unknown column(s): {bad}")


class Store:
    def __init__(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        with self._lock, self._db:
            self._db.executescript(_SCHEMA)
            self._migrate()

    def _migrate(self) -> None:
        """Bring a database from an older schema up to date. Caller holds the lock and a transaction."""
        self._swap_models()
        for table, cols in (("datasets", _NEW_DATASET_COLS), ("videos", _NEW_VIDEO_COLS), ("clips", _NEW_CLIP_COLS), ("pieces", _NEW_PIECE_COLS)):
            have = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
            for name, decl in cols:
                if name not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
        # stage marks (spec 4.8): a finished old `segment` implies the new segmentation stages, `transcribe` implies select
        now = time.time()
        # segment alone implies nothing (old transcribe also did the cutting-side work): without a finished
        # `transcribe` the video reruns from cut
        for old, news in (
            ("segment", ("cut", "pieces", "transcribe_a", "transcribe_b", "punctuate_pieces", "group")),
            ("transcribe", ("select",)),
        ):
            for new in news:
                self._db.execute(
                    "INSERT OR IGNORE INTO stages(dataset_id, video_id, stage, done, updated) "
                    "SELECT s.dataset_id, s.video_id, ?, 1, ? FROM stages s WHERE s.stage=? AND s.done=1 "
                    "AND EXISTS (SELECT 1 FROM stages t WHERE t.dataset_id=s.dataset_id "
                    "AND t.video_id=s.video_id AND t.stage='transcribe' AND t.done=1)",
                    (new, now, old),
                )
        # new-pipeline clips (text_pick set) are never auto-accepted: ones made before that rule go to review
        self._db.execute("UPDATE clips SET status='needs_review' "
                         "WHERE text_pick IS NOT NULL AND status IN ('auto', 'flagged')")
        # thresholds: values still at the old defaults move to the new ones, each step once only (a persisted
        # marker stops a later user-saved old value being rewritten on restart). v2 (2026-12-03): 8-30 s clips.
        self._migrate_thresholds("thresholds_migrated", (("clip_min_s", 2.0, 15.0), ("clip_max_s", 15.0, 25.0)))
        self._migrate_thresholds("thresholds_migrated_v2", (("clip_min_s", 15.0, 8.0), ("clip_max_s", 25.0, 30.0)))

    def _migrate_thresholds(self, marker: str, moves: tuple[tuple[str, float, float], ...]) -> None:
        if self._db.execute("SELECT 1 FROM settings WHERE key=?", (marker,)).fetchone():
            return
        self._db.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, '1')", (marker,))
        row = self._db.execute("SELECT value FROM settings WHERE key='thresholds'").fetchone()
        if not row:
            return
        try:
            data = json.loads(row["value"])
        except ValueError:
            return
        if not isinstance(data, dict):
            return
        changed = False
        for key, old, new in moves:
            if key in data and data[key] == old:
                data[key] = new
                changed = True
        if changed:
            self._db.execute("UPDATE settings SET value=? WHERE key='thresholds'", (json.dumps(data),))

    def _swap_models(self) -> None:
        """Model A used to be Qwen and model B Whisper; now A is Whisper and B is Qwen. A database whose pieces still
        have the b_* Whisper columns is converted once: A/B texts, scores, picks, provenance, stage marks and model
        choices swap, and the Whisper stats columns are renamed to a_*. Legacy clips (no text_pick) keep text_a:
        it is their only transcript. The data is updated before the rename, so it all commits together."""
        have = {r["name"] for r in self._db.execute("PRAGMA table_info(pieces)")}
        if "b_tokens" not in have:
            return
        db = self._db
        db.execute("UPDATE pieces SET text_a=text_b, text_b=text_a")
        db.execute("UPDATE clips SET text_a=text_b, text_b=text_a, score_a=score_b, score_b=score_a, "
                   "text_pick=CASE text_pick WHEN 'a' THEN 'b' ELSE 'a' END WHERE text_pick IS NOT NULL")
        db.execute("UPDATE videos SET model_a=model_b, model_b=model_a")
        for old, new in (("transcribe_a", "transcribe_tmp"), ("transcribe_b", "transcribe_a"),
                         ("transcribe_tmp", "transcribe_b")):
            db.execute("UPDATE stages SET stage=? WHERE stage=?", (new, old))
        for old, new in (("model_a", "model_tmp"), ("model_b", "model_a"), ("model_tmp", "model_b")):
            db.execute("UPDATE settings SET key=? WHERE key=?", (new, old))
        for col in ("tokens", "compression", "retry_failed"):
            db.execute(f"ALTER TABLE pieces RENAME COLUMN b_{col} TO a_{col}")

    def _write(self, sql: str, args: tuple = ()) -> sqlite3.Cursor:
        with self._lock, self._db:
            return self._db.execute(sql, args)

    def _read(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    # datasets
    def create_dataset(
        self, name: str, speaker: str, *, kind: str = "youtube",
        voice_id: str | None = None, voice_name: str | None = None, tts_model: str | None = None,
    ) -> str:
        ds_id = uuid.uuid4().hex[:12]
        self._write(
            "INSERT INTO datasets(id, name, speaker, created, kind, voice_id, voice_name, tts_model) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (ds_id, name, speaker, time.time(), kind, voice_id, voice_name, tts_model),
        )
        return ds_id

    def get_dataset(self, dataset_id: str) -> dict | None:
        rows = self._read("SELECT * FROM datasets WHERE id=?", (dataset_id,))
        return rows[0] if rows else None

    def list_datasets(self) -> list[dict]:
        return self._read("SELECT * FROM datasets ORDER BY created, id")

    def set_dataset_speaker(self, dataset_id: str, speaker: str) -> None:
        self._write("UPDATE datasets SET speaker=? WHERE id=?", (speaker, dataset_id))

    # videos
    def add_video(
        self, dataset_id: str, video_id: str, url: str, *,
        origin: str = "dashboard", source: str = "youtube", status: VideoStatus = "queued",
    ) -> bool:
        cur = self._write(
            "INSERT OR IGNORE INTO videos(dataset_id, id, url, status, origin, source) VALUES (?,?,?,?,?,?)",
            (dataset_id, video_id, url, status, origin, source),
        )
        return cur.rowcount == 1

    def update_video(self, dataset_id: str, video_id: str, **fields: Any) -> None:
        _check(fields, VIDEO_COLS)
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        self._write(
            f"UPDATE videos SET {sets} WHERE dataset_id=? AND id=?",
            (*fields.values(), dataset_id, video_id),
        )

    def list_videos(self, dataset_id: str) -> list[dict]:
        return self._read("SELECT * FROM videos WHERE dataset_id=? ORDER BY rowid", (dataset_id,))

    def delete_video(self, dataset_id: str, video_id: str) -> None:
        """Remove the video with its stage marks, clips and takes."""
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM takes WHERE dataset_id=? AND clip_id LIKE ? ESCAPE '\\'",
                (dataset_id, video_id.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "\\_%"),
            )
            for table, col in (("videos", "id"), ("stages", "video_id"), ("clips", "video_id"), ("pieces", "video_id")):
                self._db.execute(f"DELETE FROM {table} WHERE dataset_id=? AND {col}=?", (dataset_id, video_id))

    # takes (ElevenLabs TTS: one row per generated audio of a clip)
    def add_take(self, dataset_id: str, clip_id: str, *, seed: int, raw_file: str, fmt: str, chars: int) -> int:
        """Add the next take of the clip; it becomes the only chosen one. Returns its number."""
        with self._lock, self._db:
            n = self._db.execute(
                "SELECT COALESCE(MAX(take), 0) + 1 FROM takes WHERE dataset_id=? AND clip_id=?", (dataset_id, clip_id)
            ).fetchone()[0]
            self._db.execute("UPDATE takes SET chosen=0 WHERE dataset_id=? AND clip_id=?", (dataset_id, clip_id))
            self._db.execute(
                "INSERT INTO takes(dataset_id, clip_id, take, seed, raw_file, fmt, chars, chosen, created) "
                "VALUES (?,?,?,?,?,?,?,1,?)",
                (dataset_id, clip_id, n, seed, raw_file, fmt, chars, time.time()),
            )
        return n

    def update_take(self, dataset_id: str, clip_id: str, take: int, **fields: Any) -> None:
        _check(fields, TAKE_UPDATE_COLS)
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        self._write(
            f"UPDATE takes SET {sets} WHERE dataset_id=? AND clip_id=? AND take=?",
            (*fields.values(), dataset_id, clip_id, take),
        )

    def takes(self, dataset_id: str, clip_id: str) -> list[dict]:
        return self._read("SELECT * FROM takes WHERE dataset_id=? AND clip_id=? ORDER BY take", (dataset_id, clip_id))

    def chosen_take(self, dataset_id: str, clip_id: str) -> dict | None:
        rows = self._read("SELECT * FROM takes WHERE dataset_id=? AND clip_id=? AND chosen=1", (dataset_id, clip_id))
        return rows[0] if rows else None

    def choose_take(self, dataset_id: str, clip_id: str, take: int) -> bool:
        """Make this take the only chosen one; False when the clip has no such take."""
        with self._lock, self._db:
            if not self._db.execute(
                "SELECT 1 FROM takes WHERE dataset_id=? AND clip_id=? AND take=?", (dataset_id, clip_id, take)
            ).fetchone():
                return False
            self._db.execute("UPDATE takes SET chosen=(take=?) WHERE dataset_id=? AND clip_id=?", (take, dataset_id, clip_id))
        return True

    # stages
    def mark_stage(self, dataset_id: str, video_id: str, stage: Stage, done: bool) -> None:
        self._write(
            "INSERT OR REPLACE INTO stages(dataset_id, video_id, stage, done, updated) "
            "VALUES (?,?,?,?,?)",
            (dataset_id, video_id, stage, int(done), time.time()),
        )

    def stage_done(self, dataset_id: str, video_id: str, stage: Stage) -> bool:
        rows = self._read(
            "SELECT done FROM stages WHERE dataset_id=? AND video_id=? AND stage=?",
            (dataset_id, video_id, stage),
        )
        return bool(rows and rows[0]["done"])

    # clips
    def replace_clips(self, dataset_id: str, video_id: str, clips: list[dict]) -> None:
        for c in clips:
            _check({k: v for k, v in c.items() if k != "id"}, CLIP_COLS)
        with self._lock, self._db:
            self._db.execute(
                "DELETE FROM clips WHERE dataset_id=? AND video_id=?", (dataset_id, video_id)
            )
            for c in clips:
                row = {**c, "dataset_id": dataset_id, "video_id": video_id}
                cols = ", ".join(row)
                marks = ", ".join("?" for _ in row)
                self._db.execute(
                    f"INSERT INTO clips({cols}) VALUES ({marks})", tuple(row.values())
                )

    def update_clip(self, dataset_id: str, clip_id: str, **fields: Any) -> None:
        _check(fields, CLIP_COLS)
        if not fields:
            return
        sets = ", ".join(f"{k}=?" for k in fields)
        self._write(
            f"UPDATE clips SET {sets} WHERE dataset_id=? AND id=?",
            (*fields.values(), dataset_id, clip_id),
        )

    def update_clip_if(self, dataset_id: str, clip_id: str, expect: dict[str, Any], **fields: Any) -> bool:
        """Compare-and-set: apply `fields` only while every `expect` column still holds its value (NULL-safe).
        Returns False, writing nothing, when the clip changed since it was read (for example a review edit)."""
        _check(fields, CLIP_COLS)
        _check(expect, CLIP_COLS)
        if not fields:
            return False
        sets = ", ".join(f"{k}=?" for k in fields)
        conds = "".join(f" AND {k} IS ?" for k in expect)
        cur = self._write(
            f"UPDATE clips SET {sets} WHERE dataset_id=? AND id=?{conds}",
            (*fields.values(), dataset_id, clip_id, *expect.values()),
        )
        return cur.rowcount == 1

    def get_clip(self, dataset_id: str, clip_id: str) -> dict | None:
        rows = self._read("SELECT * FROM clips WHERE dataset_id=? AND id=?", (dataset_id, clip_id))
        return rows[0] if rows else None

    def clips(
        self,
        dataset_id: str,
        *,
        video_id: str | None = None,
        statuses: list[str] | None = None,
    ) -> list[dict]:
        sql = "SELECT * FROM clips WHERE dataset_id=?"
        args: list[Any] = [dataset_id]
        if video_id is not None:
            sql += " AND video_id=?"
            args.append(video_id)
        if statuses is not None:
            if not statuses:
                return []
            sql += f" AND status IN ({', '.join('?' for _ in statuses)})"
            args.extend(statuses)
        return self._read(sql + " ORDER BY video_id, idx", tuple(args))

    # pieces
    def replace_pieces(self, dataset_id: str, video_id: str, pieces: list[dict]) -> None:
        for p in pieces:
            _check({k: v for k, v in p.items() if k != "idx"}, PIECE_COLS)
        with self._lock, self._db:
            self._db.execute("DELETE FROM pieces WHERE dataset_id=? AND video_id=?", (dataset_id, video_id))
            for p in pieces:
                row = {**_piece_in(p), "dataset_id": dataset_id, "video_id": video_id}
                cols = ", ".join(row)
                marks = ", ".join("?" for _ in row)
                self._db.execute(f"INSERT INTO pieces({cols}) VALUES ({marks})", tuple(row.values()))

    def pieces(self, dataset_id: str, video_id: str) -> list[dict]:
        return [_piece_out(r) for r in self._read(
            "SELECT * FROM pieces WHERE dataset_id=? AND video_id=? ORDER BY idx", (dataset_id, video_id)
        )]

    def update_piece(self, dataset_id: str, video_id: str, idx: int, **fields: Any) -> None:
        _check(fields, PIECE_COLS)
        if not fields:
            return
        fields = _piece_in(fields)
        sets = ", ".join(f"{k}=?" for k in fields)
        self._write(
            f"UPDATE pieces SET {sets} WHERE dataset_id=? AND video_id=? AND idx=?",
            (*fields.values(), dataset_id, video_id, idx),
        )

    # settings
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        rows = self._read("SELECT value FROM settings WHERE key=?", (key,))
        return rows[0]["value"] if rows else default

    def set_setting(self, key: str, value: str) -> None:
        self._write("INSERT OR REPLACE INTO settings(key, value) VALUES (?,?)", (key, value))

    def stt_provider(self) -> str:
        """The STT model provider chosen on the Settings page: "local" (default) or "elevenlabs"."""
        value = self.get_setting("stt_provider")
        return value if value in STT_PROVIDERS else "local"

    def get_thresholds(self) -> Thresholds:
        raw = self.get_setting("thresholds")
        return Thresholds.model_validate_json(raw) if raw else Thresholds()

    def set_thresholds(self, t: Thresholds) -> None:
        self.set_setting("thresholds", t.model_dump_json())
