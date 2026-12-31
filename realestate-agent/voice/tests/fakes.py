"""Test doubles for the session and the call controller."""

import threading
import time
from types import SimpleNamespace

SLOT_PROMPT = "the slot's own prompt"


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
    def __init__(self, command_delay: float = 0, start_delay: float = 0, fail_on: str | None = None, emit=None,
                 close_on_start=None) -> None:
        self.emit = emit
        self.close_on_start = close_on_start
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
        if self.close_on_start is not None:
            self.emit(self.close_on_start)

    def on_command(self, command: dict) -> None:
        time.sleep(self.command_delay)
        self.commands.append(command)
        if command.get("type") == self.fail_on:
            raise RuntimeError("boom")
        if command.get("type") == "say":
            self.emit({"type": "said", "text": command["text"]})
        if command.get("type") == "close_me":
            from revoice.app import CloseCall
            self.emit({"type": "goodbye"})
            self.emit(CloseCall(1000, "end_call"))

    def end(self, reason: str) -> None:
        with self._lock:
            self.ended.append(reason)


class FakeCallSession(FakeSession):
    """A VoiceSession stand-in for the call controller: records commands, the installed tools and system prompt, and
    plays session events (play) through the emit the controller attached, as the real session does."""

    def __init__(self) -> None:
        super().__init__()
        self.emit = None
        self.shop = None
        self.tools_enabled = False
        self.conversation = SimpleNamespace(system_prompt=SLOT_PROMPT)
        self.reply_filter_factory = None
        self.instructions: list[str] = []
        self.lines: list[str] = []
        self.idle = True          # what wait_idle answers
        self.idle_waits: list = []   # per wait_idle call: the type of the last command before it
        self.audio = SimpleNamespace(output_format={"sample_rate": 32000, "channels": 1, "encoding": "pcm_s16le"})

    @property
    def system_prompt(self) -> str:
        return self.conversation.system_prompt

    def attach(self, emit, send_binary) -> None:
        super().attach(emit, send_binary)
        bind = getattr(self.shop, "bind_emit", None)
        if bind is not None:
            bind(emit)

    def detach(self) -> None:
        super().detach()
        self.emit = None

    def set_tools(self, executor) -> None:
        old, self.shop = self.shop, executor
        self.tools_enabled = executor is not None
        if old is not executor and getattr(old, "bind_emit", None) is not None:
            old.bind_emit(None)
        if self.emit is not None and getattr(executor, "bind_emit", None) is not None:
            executor.bind_emit(self.emit)

    def set_system_prompt(self, prompt: str) -> None:
        self.conversation.system_prompt = prompt

    def warm_llm(self) -> None:
        self.warmed = (self.conversation.system_prompt, self.shop)

    def say_line(self, text: str) -> bool:
        self.lines.append(text)
        return True

    def inject_instruction(self, text: str) -> None:
        self.instructions.append(text)

    def wait_idle(self, timeout: float) -> bool:
        self.idle_waits.append(self.commands[-1]["type"] if self.commands else None)
        return self.idle

    def play(self, event: dict) -> None:
        self.emit(event)

    def types(self) -> list[str]:
        return [c.get("type") for c in self.commands]
