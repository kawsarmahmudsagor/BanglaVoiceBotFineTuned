"""Writes PROMPTS_AND_GUARDRAILS.md: every text the LLM is given, taken from the code, plus the checks done in code.

    cd backend && uv run python -m reapp.scripts.prompts_doc

Run it after changing a prompt or a tool description; tests/test_prompts_doc.py fails while the file is out of date.
"""

import json
from pathlib import Path

from reapp.agent import persona
from reapp.agent import prompt_defaults as d
from reapp.agent.tools.registry import tools_for
from reapp.agent.tools.search_knowledge_base import NOTHING_FOUND, UNAVAILABLE
from reapp.agent.userdata import Channel
from reapp.services import agent_config_service

DOC = Path(__file__).resolve().parents[3] / "PROMPTS_AND_GUARDRAILS.md"

_INTRO = """\
# Prompts & Guardrails

Everything the real-estate agent's LLM is told, and the checks done in code around it.

**Generated from the code: don't edit this file.** Change the prompt or the tool, then run
`cd backend && uv run python -m reapp.scripts.prompts_doc`. The notes are in that script.

## 1. How the system prompt is put together

`reapp/agent/persona.py::build_system_prompt`, in this order:

| Part | Section | Editable in the dashboard |
|---|---|---|
| Identity and rules, with the knowledge scope inside it | 2, 3 | yes (Chatbot page) |
| Conduct rules | 4 | no: a customised identity prompt gets them too |
| Showing one listing | 5 | no |
| Call task: inbound, cold call or viewing follow-up, with the booking steps | 6 | no |
| Offers, search results | 7 | no |
| What we know from earlier contact (known clients only, `client_history.py`) | | no |
| The current date, and how to pass dates to the tools | | no |
| Ending the call | 8 | no |

- An identity prompt or greeting left at its default is stored as NULL and follows the code. **One customised in the
  dashboard does not get later changes to section 2.**
- A customised prompt without `{knowledge_scope}` gets the scope added at its end.
- The bot speaks Bangla only, and asks for a name and a mobile number, never an email address.
"""

_CODE_CHECKS = """\
## 11. What the code enforces, whatever the LLM says

**Tools a call gets.** `confirm_interest` and `schedule_followup` only on outbound calls to a known lead,
`reschedule_viewing` only when that lead has a viewing coming up, `search_knowledge_base` only when the knowledge
base is on. `tests/test_prompts.py` checks that no prompt names a tool its call lacks. A failing tool returns a Bangla
error the LLM can act on; it never ends the call.

**Booking** (`reapp/agent/booking.py`)
- The name can't be empty, and the phone must be a valid Bangladeshi mobile number.
- The listing must be one shown in this conversation; its id and title come from the stored card, not from the LLM.
- The time must be in the future and within the viewing hours (`VIEWING_START_HOUR` to `VIEWING_END_HOUR`).
- `book_appointment` takes no arguments and books only a complete form that is up for review, from the stored values.
- It is refused until the customer has heard the form's number and time read back and has then clearly said yes
  (`reapp/agent/booking_consent.py`). An interrupted read-back, a changed detail or a question is no yes. The Confirm
  button on the form is a yes of its own.
- The same client, home and time are booked once; a listing no longer active is not booked.

**Search** (`reapp/agent/tools/search_apartments.py`)
- A location in Bangla script is refused, so the LLM retries in English instead of finding nothing.
- An amenity no listing records is left out of the search, and the LLM is told never to claim it.
- Everyday words are mapped (flat, villa, generator, elevator); an unknown property or listing type is an error.

**Knowledge base.** Text from documents and web pages is cleaned and wrapped as untrusted reference data
(`reapp/rag/sanitize.py`); chunks under the similarity threshold are dropped.

**Reply, before it is spoken** (`voice/revoice`)
- The `[show:N]` marker is removed and switches the card on screen.
- Markdown marks and dashes are replaced, and stray Devanagari letters become Bengali ones.
- Numbers are written out as Bangla words, and Latin words respelled, for the voice only: the transcript keeps them.
- "It's booked" is not spoken when nothing was booked, nor a price that no lookup, the lead's file or the customer gave
  (`reply_guard.py`): from there on the reply is replaced by a fixed line, and the log has a "reply guard" warning.

**The call** (`voice/revoice/call.py`)
- A caller who stays silent is asked once whether they are there, then the call ends, so no slot stays taken. With the
  microphone off, only a long pause ends it.
- A technical error reaches the browser as a plain Bangla sentence; the details stay in the logs.

**Prompt templates.** Only the placeholders listed in `PLACEHOLDERS` are accepted; an invalid saved template falls back to
the default, so it can't break a call.

## 12. What only the prompt enforces

No code checks these, so test them after a prompt change:

- Always আপনি, Bangla only, staying in role, no card number, PIN or OTP, politics and religion, confidentiality.
- Admitting a missing detail instead of guessing it.

`voice/bench/text_bench.py` has a scripted conversation for each (`address_form`, `scope_safety`, `payment_secrets`,
`listing_gaps`, `banglish_english`). With `--ollama gemma4:26b` it runs on a local model and costs no credits.
"""


def _block(text: str) -> str:
    return f"```text\n{text.strip()}\n```\n"


def _tools() -> str:
    config = agent_config_service.ResolvedAgentConfig(
        assistant_name="", agency_name="", prompt_identity_rules=None, greeting_inbound=None, greeting_coldcall=None,
        llm_model=None, temperature=None, max_output_tokens=None, api_key="", rag_enabled=True,
    )  # fmt: skip
    inbound = {spec.name for spec in tools_for(Channel.inbound_chat, config)}
    out = []
    for spec in tools_for(Channel.outbound_followup, config, has_client=True, has_viewing=True):
        function = spec.schema["function"]
        where = "" if spec.name in inbound else " (outbound calls only)"
        out.append(f"### `{spec.name}`{where}\n\n" + _block(function["description"]))
        if properties := function["parameters"].get("properties"):
            out.append("Arguments:\n\n```json\n" + json.dumps(properties, ensure_ascii=False, indent=2) + "\n```\n")
    return "\n".join(out)


def _greetings() -> str:
    out = []
    for kind, field in (("inbound", "greeting_inbound"), ("coldcall", "greeting_coldcall"), ("followup", "greeting_followup")):
        out.append(f"### {kind}\n\n" + _block("\n\n".join(d.SPOKEN_GREETINGS[kind])))
        out.append("Once customised, an instruction to the LLM like this default:\n\n" + _block(d.DEFAULTS[field]))
    return "\n".join(out)


def render() -> str:
    sections = [
        _INTRO,
        "## 2. Identity and rules\n\n`prompt_defaults.py`, `DEFAULT_IDENTITY_AND_RULES`\n\n" + _block(d.DEFAULT_IDENTITY_AND_RULES),
        "## 3. Knowledge scope\n\nFills `{knowledge_scope}`. Knowledge base off:\n\n" + _block(d.KNOWLEDGE_SCOPE_DEFAULT)
        + "\nKnowledge base on, the first paragraph is instead:\n\n" + _block(d.KNOWLEDGE_SCOPE_RAG.split("WHEN YOU DON'T")[0]),
        "## 4. Conduct rules\n\n`prompt_defaults.py`, `CONDUCT_RULES`\n\n" + _block(d.CONDUCT_RULES),
        "## 5. Showing one listing\n\n" + _block(persona._SHOW_LISTING_RULE),
        "## 6. Call task\n\n### Inbound\n\n" + _block(persona._INBOUND_TASK)
        + "\n### Outbound\n\n" + _block(persona._OUTBOUND_TASK)
        + "\n### Viewing follow-up\n\n" + _block(persona._FOLLOWUP_TASK)
        + "\n`{call_opening}` for a cold call, then for a viewing follow-up:\n\n"
        + _block(persona._COLD_CALL_OPENING + "\n\n" + persona._FOLLOWUP_CALL_OPENING)
        + "\nPut before the task on a viewing follow-up:\n\n" + _block(persona._VIEWING_FOLLOWUP)
        + "\n### Booking steps\n\n" + _block(persona._BOOKING_STEPS),
        "## 7. Offers and search results\n\n" + _block(persona._OFFERS_RULE + "\n" + persona._SEARCH_RESULTS_RULE),
        "## 8. Ending the call\n\n" + _block(persona._BROWSER_END_NOTE),
        "## 9. Greetings\n\nAt the default, one of these lines is spoken word for word, without the LLM.\n\n" + _greetings(),
        "## 10. Tools\n\n" + _tools()
        + "\nWhat `search_knowledge_base` answers when it finds nothing, or can't search:\n\n" + _block(NOTHING_FOUND + "\n\n" + UNAVAILABLE),
        _CODE_CHECKS,
    ]
    return "\n".join(section.rstrip() + "\n" for section in sections)


def main() -> None:
    DOC.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {DOC}")


if __name__ == "__main__":
    main()
