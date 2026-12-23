from types import SimpleNamespace as NS

from reapp.agent.tools.registry import _SPECS
from revoice.jev_profile import REAL_ESTATE, Assistant
from voicebot.jev.small_models import DEFAULT_QUICK_MODEL

SCHEMAS = [s.schema for s in _SPECS]


def test_off_or_without_a_key_there_is_no_helper_and_a_new_key_gets_a_new_client():
    settings = NS(jev_enabled=False, api_key="a", quick_line_model=DEFAULT_QUICK_MODEL)
    assistant = Assistant(lambda: settings, lambda name: {"Uttara": "উত্তরা"}.get(name, name))
    assert assistant.for_call(SCHEMAS) is None
    settings.jev_enabled, settings.api_key = True, ""
    assert assistant.for_call(SCHEMAS) is None
    settings.api_key = "a"
    first, again = assistant.for_call(SCHEMAS), assistant.for_call(SCHEMAS)
    settings.api_key = "b"
    assert first.models is again.models is not assistant.for_call(SCHEMAS).models
    assert first.profile.names["Uttara"] == ("Uttara", "উত্তরা")


def test_the_profile_names_only_tools_that_exist():
    tools = {s.name for s in _SPECS} | {"search_knowledge_base"}   # offered while the knowledge base is on
    assert set(REAL_ESTATE.lookups) <= tools and all(set(names) <= tools for names, _ in REAL_ESTATE.steps.values())
