"""Test doubles for the session and the call controller."""

import threading
import time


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
    def __init__(self, command_delay: float = 0, start_delay: float = 0, fail_on: str | None = None) -> None:
        self.command_delay = command_delay
        self.start_delay = start_delay
        self.fail_on = fail_on
        self.started = False
        self.commands: list[dict] = []
        self.ended: list[str] = []
        self._lock = threading.Lock()

    def start(self) -> None:
        time.sleep(self.start_delay)
        self.started = True

    def on_command(self, command: dict) -> None:
        time.sleep(self.command_delay)
        self.commands.append(command)
        if command.get("type") == self.fail_on:
            raise RuntimeError("boom")

    def end(self, reason: str) -> None:
        with self._lock:
            self.ended.append(reason)
