"""Append-only JSONL log of everything the TTS playground does: model loads and speak requests.

One JSON object per line, all durations in seconds. Default path: tts-playground/logs/tts.jsonl
(override with TTS_LOG). Read it with e.g. `pandas.read_json(path, lines=True)` or `jq`.
"""
from __future__ import annotations

import json
import os
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(os.environ.get("TTS_LOG", Path(__file__).resolve().parent / "logs" / "tts.jsonl"))
SESSION = f"{socket.gethostname()}-{os.getpid()}-{int(time.time())}"
_lock = threading.Lock()


def log(event: str, **fields) -> None:
    """Write one record. Never raises: a logging failure must not break synthesis."""
    rec = {"ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds"), "event": event,
           "session": SESSION, "gpu": "unknown", **fields}  # UI venv has no torch: callers pass gpu= when known
    try:
        line = json.dumps(rec, ensure_ascii=False, default=str) + "\n"
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(line)
    except (OSError, TypeError, ValueError) as e:
        print(f"runlog: cannot write {LOG_PATH}: {e}")
