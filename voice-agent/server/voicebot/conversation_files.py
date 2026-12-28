"""Conversations saved for reading: one plain text file each, only what was said and which tools ran.

logs/conversations/<channel>_<start time>_<conversation id>.txt

Written as the conversation goes, so a crash loses nothing that was already said, and never cleaned up (the timing logs
are turn_files). A conversation in which the customer said nothing gets no file.

    python -m voicebot.conversation_files      # files for the conversations already in logs/turns.jsonl
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

CONVERSATIONS_SUBDIR = "conversations"


class ConversationFile:
    """One conversation's file. What the bot says first is held back until the customer says something."""

    def __init__(self, folder: Path, channel: str, conversation_id: str, *, you: str = "Customer", bot: str = "Agent") -> None:
        self._folder, self._channel, self._id = Path(folder), channel, conversation_id
        self._names = {"user": you, "assistant": bot}
        self._held: list[str] = []
        self._started: datetime | None = None
        self.path: Path | None = None

    def add(self, role: str, text: str | None, at: datetime, *, note: str = "") -> None:
        """role "user" or "assistant" with what was said, or "tool" with the call as text."""
        text = " ".join((text or "").split())
        if not text:
            return
        at = at.astimezone()
        self._started = self._started or at
        clock = at.strftime("%H:%M:%S")
        if role == "tool":
            line = f"[{clock}]   (tool) {text}\n"
        else:
            line = f"[{clock}] {self._names[role]}: {text}{f'  ({note})' if note else ''}\n"
        self._held.append(line)
        if self.path is None:
            if role != "user":
                return
            self._folder.mkdir(parents=True, exist_ok=True)
            self.path = self._folder / f"{self._channel}_{self._started:%Y-%m-%d_%H-%M-%S}_{self._id}.txt"
            self._held.insert(0, f"Conversation {self._id}\nChannel: {self._channel}\n"
                                 f"Started: {self._started:%Y-%m-%d %H:%M:%S %Z}\n\n")
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("".join(self._held))
        self._held = []


def tool_line(name: str | None, arguments) -> str:
    args = arguments if isinstance(arguments, str) else json.dumps(arguments or {}, ensure_ascii=False)
    return f"{name or 'tool'} {args}"


def _when(value) -> datetime:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return datetime.now(timezone.utc)


class ConversationLog:
    """metrics_sink of the playground: a new file after each Clear or Start call. Never raises."""

    def __init__(self, logs_dir: Path, channel: str = "voice") -> None:
        self._folder, self._channel = Path(logs_dir) / CONVERSATIONS_SUBDIR, channel
        self._lock = threading.Lock()
        self._file: ConversationFile | None = None
        self.audio = None   # voicebot.call_audio.ConversationAudio, or None: ends with the conversation

    @property
    def folder(self) -> Path:
        return self._folder

    def current(self) -> ConversationFile:
        """The running conversation's file; its path is None until the customer says something."""
        with self._lock:
            return self._open()

    def _open(self) -> ConversationFile:
        if self._file is None:
            self._file = ConversationFile(self._folder, self._channel, str(uuid.uuid4()), you="You", bot="Bot")
        return self._file

    def __call__(self, record: dict) -> None:
        try:
            if record.get("event") == "conversation_cleared" and self.audio is not None:
                self.audio.end()
            with self._lock:
                self._write(record)
        except Exception:
            log.exception("could not save the conversation")

    def _write(self, record: dict) -> None:
        event = record.get("event")
        if event == "conversation_cleared":
            self._file = None
        if event is not None and event != "greeting":
            return
        self._open()
        at, note = _when(record.get("ts")), "interrupted" if record.get("interrupted") else ""
        if event == "greeting":
            self._file.add("assistant", record.get("text"), at, note=note)
            return
        self._file.add("user", record.get("transcript"), _when(record.get("origin_ts") or record.get("ts")))
        for call in record.get("tool_calls") or []:
            self._file.add("tool", tool_line(call.get("name"), call.get("arguments")), at)
        heard = record.get("heard")   # an interrupted reply: only what was played
        self._file.add("assistant", record.get("reply") if heard is None else heard, at, note=note)


def main() -> None:
    from voicebot.web import LOGS_DIR
    folder = LOGS_DIR / CONVERSATIONS_SUBDIR
    if any(folder.glob("*.txt")):
        raise SystemExit(f"{folder} already has conversations; nothing was written")
    sink = ConversationLog(LOGS_DIR)
    with open(LOGS_DIR / "turns.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                sink(json.loads(line))
    print(f"{len(list(folder.glob('*.txt')))} conversations saved in {folder}")


if __name__ == "__main__":
    main()
