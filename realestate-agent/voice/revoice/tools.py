"""The real-estate agent's tools as the session's ToolExecutor (spec §7.2)."""

import json
import threading

from reapp.agent.tools.registry import ToolSpec, run_tool
from reapp.agent.userdata import SessionUserdata
from revoice.reply_guard import Facts
from voicebot.tools_api import ToolExecutor

UNKNOWN_TOOL_ERROR = "এই নামে কোনো টুল নেই; তালিকার একটি টুল ব্যবহার করুন।"

# Tools that read or change the booking form; the browser's form commands take the same lock.
BOOKING_TOOLS = frozenset({"update_booking_form", "book_appointment"})


def tool_text(result: dict) -> str:
    """A tool result ({"result": ...} or {"error": ...}) as transcript text."""
    value = result.get("result", result.get("error"))
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


class RealEstateTools(ToolExecutor):
    """Runs the call's tools (reapp tools_for specs) through run_tool, records each call in the transcript, and sends
    the tools' UI events through the session's emit. booking_lock serializes the booking tools against the call's
    booking form commands, so a Confirm click and the LLM's book_appointment never both book."""

    def __init__(self, userdata: SessionUserdata, specs: list[ToolSpec], recorder,
                 *, booking_lock: "threading.Lock | None" = None) -> None:
        self._userdata = userdata
        self._specs = {spec.name: spec for spec in specs}
        self._recorder = recorder
        self.booking_lock = booking_lock if booking_lock is not None else threading.Lock()
        self.facts = Facts(userdata)   # the amounts a reply may name (revoice.reply_guard)
        self._called: list[str] = []   # every tool name called this call, in order

    def schemas(self) -> list[dict]:
        return [spec.schema for spec in self._specs.values()]

    def offers(self, name: str) -> bool:
        return name in self._specs

    @staticmethod
    def ends_reply(names: list[str]) -> bool:
        """end_call alone: the goodbye was said with it (or ListingFocusFilter adds one), so the LLM isn't asked again."""
        return bool(names) and set(names) == {"end_call"}

    @property
    def call_count(self) -> int:
        return len(self._called)

    def called_since(self, count: int) -> list[str]:
        """The tool names called after the first count calls."""
        return self._called[count:]

    def call(self, name: str, args: dict) -> dict:
        self._called.append(name)
        spec = self._specs.get(name)
        if spec is None:
            result = {"error": UNKNOWN_TOOL_ERROR}
        elif name in BOOKING_TOOLS:
            with self.booking_lock:
                result = run_tool(spec, self._userdata, args)
        else:
            result = run_tool(spec, self._userdata, args)
        if "result" in result:
            self.facts.add([args, result["result"]])   # args: a budget the customer said in words
        self._recorder.add("tool", tool_text(result), tool_name=name, tool_args=args)
        return result

    def bind_emit(self, emit) -> None:
        """The session's emit on attach; None (detach) leaves the last one, so a late tool event is not lost."""
        if emit is not None:
            self._userdata.emit = emit
