"""Test doubles for the session and the call controller."""

import threading


class FakeSession:
    def __init__(self) -> None:
        self.commands: list[dict] = []
        self.audio: list[bytes] = []
        self.attached = 0
        self.detached = 0

    def attach(self, emit, send_binary) -> None:
        self.attached += 1
        self.emit = emit

    def detach(self) -> None:
        self.detached += 1

    def handle(self, command: dict) -> None:
        self.commands.append(command)

    def on_client_audio(self, data: bytes) -> None:
        self.audio.append(data)


class FakeController:
    def __init__(self) -> None:
        self.started = False
        self.commands: list[dict] = []
        self.ended: list[str] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        self.started = True

    def on_command(self, command: dict) -> None:
        self.commands.append(command)

    def end(self, reason: str) -> None:
        with self._lock:
            self.ended.append(reason)
