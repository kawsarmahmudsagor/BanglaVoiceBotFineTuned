"""System prompt plus trimmed chat history. See spec §4.4 (v3 RAG: spec §4.3)."""
from __future__ import annotations

from voicebot.config import DEFAULT_RAG_TEMPLATE_BN


class Conversation:
    def __init__(self, system_prompt: str, history_turns: int, *,
                 rag_template: str = DEFAULT_RAG_TEMPLATE_BN) -> None:
        self.system_prompt = system_prompt
        self.rag_template = rag_template
        self.history_turns = history_turns
        self._turns: list[tuple[str, str]] = []
        self._steps: list[list[dict]] = []   # per exchange: the tool calls and results before the reply
        self.greeting = ""                   # the call's greeting (voicebot.greeting): the first assistant message

    @property
    def turns(self) -> list[tuple[str, str]]:
        return list(self._turns)

    def messages(self, user_text: str, context: str = "") -> list[dict]:
        """Context goes into this request's system message only; history never stores it.
        The template is filled with str.replace, not str.format, so other braces are kept."""
        system = self.system_prompt
        if context:
            system += "\n\n" + self.rag_template.replace("{context}", context)
        msgs = [{"role": "system", "content": system}]
        if self.greeting:
            msgs.append({"role": "assistant", "content": self.greeting})   # kept however long the history is
        n = self.history_turns if self.history_turns > 0 else 0
        recent = list(zip(self._turns, self._steps))[-n:] if n else []
        for (user, assistant), steps in recent:
            msgs.append({"role": "user", "content": user})
            msgs.extend(dict(m) for m in steps)
            msgs.append({"role": "assistant", "content": assistant})
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def add_exchange(self, user: str, assistant: str, *, steps: list[dict] | None = None) -> None:
        """steps: the reply's tool calls and results (voicebot.tool_loop), kept so later turns know the product ids."""
        self._turns.append((user, assistant))
        self._steps.append([dict(m) for m in steps or []])

    def set_greeting(self, text: str) -> None:
        """What the bot said when the call started, so the LLM does not greet again."""
        self.greeting = text

    def clear(self) -> None:
        self._turns.clear()
        self._steps.clear()
        self.greeting = ""
