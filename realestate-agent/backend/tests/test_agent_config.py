import pytest
from cryptography.fernet import Fernet
from sqlalchemy import text

from reapp.agent.persona import build_system_prompt, knowledge_scope_text
from reapp.agent.prompt_defaults import (
    DEFAULT_GREETING_INBOUND,
    DEFAULT_IDENTITY_AND_RULES,
)
from reapp.agent.userdata import Channel, SessionUserdata
from reapp.config import get_settings
from reapp.db.session import SessionLocal
from reapp.repositories import agent_config_repo
from reapp.services import agent_config_service
from reapp.services.agent_config_service import render_template
from reapp.services.secrets import decrypt_secret

_COLUMNS = [
    "assistant_name", "agency_name", "agency_phone", "agency_address", "prompt_identity_rules",
    "greeting_inbound", "greeting_coldcall", "llm_model", "temperature", "max_output_tokens",
    "reasoning_effort", "api_key_encrypted", "stt_model", "tts_model", "tts_ref", "tts_fast",
    "tts_nfe_step", "tts_sh_voices", "rag_enabled", "rag_top_k", "rag_similarity_threshold",
    "embedding_model", "chunk_size", "chunk_overlap", "embedding_migration_status",
    "embedding_migration_target", "embedding_migration_error", "greeting_followup",
    "barge_in_enabled", "speaker_filter", "jev_enabled", "quick_replies_enabled", "quick_line_model",
]  # fmt: skip


@pytest.fixture(autouse=True)
def _restore_config_row():
    """Snapshots the singleton row and puts it back after each test."""
    db = SessionLocal()
    try:
        agent_config_repo.get_or_create(db)
        snapshot = db.execute(text(f"select {', '.join(_COLUMNS)} from agent_config")).mappings().one()
        snapshot = dict(snapshot)
    finally:
        db.close()
    yield
    db = SessionLocal()
    try:
        sets = ", ".join(f"{col} = :{col}" for col in _COLUMNS)
        db.execute(text(f"update agent_config set {sets}"), snapshot)
        db.commit()
    finally:
        db.close()


@pytest.fixture
def encryption_key(monkeypatch):
    key = Fernet.generate_key().decode()
    monkeypatch.setattr(get_settings(), "settings_encryption_key", key)
    return key


@pytest.fixture
def no_encryption_key(monkeypatch):
    monkeypatch.setattr(get_settings(), "settings_encryption_key", "")


def _reset_all(api):
    body = {
        field: None
        for field in (
            "assistant_name", "agency_name", "agency_phone", "agency_address",
            "prompt_identity_rules", "greeting_inbound", "greeting_coldcall",
            "llm_model", "temperature", "max_output_tokens", "reasoning_effort", "greeting_followup",
            "stt_model", "tts_model", "tts_ref", "tts_fast", "tts_nfe_step", "tts_sh_voices",
        )
    }  # fmt: skip
    body["api_key"] = ""
    response = api.patch("/api/agent-config", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _inbound():
    return SessionUserdata(channel=Channel.inbound_chat)


# --- env fallback ------------------------------------------------------------------


def test_null_config_falls_back_to_env(api):
    settings = get_settings()
    body = _reset_all(api)
    assert body["assistant_name"] == settings.agent_display_name
    assert body["agency_name"] == settings.agency_name
    # No saved model: the voice service picks its own default.
    for field in ("llm_model", "stt_model", "tts_model", "tts_ref", "tts_fast", "tts_nfe_step", "tts_sh_voices"):
        assert body[field] is None, field
    assert body["prompt_is_default"] is True
    assert body["prompt_identity_rules"] == DEFAULT_IDENTITY_AND_RULES
    assert body["greeting_inbound"] == DEFAULT_GREETING_INBOUND
    assert body["has_api_key"] is False


def test_patch_sets_and_null_resets(api):
    body = api.patch(
        "/api/agent-config",
        json={"assistant_name": "  Nadia ", "agency_name": "Test Homes", "temperature": 0.4},
    ).json()
    assert body["assistant_name"] == "Nadia"
    assert body["agency_name"] == "Test Homes"
    assert body["temperature"] == 0.4
    # Unsent fields are untouched; null goes back to the env default.
    body = api.patch("/api/agent-config", json={"assistant_name": None}).json()
    assert body["assistant_name"] == get_settings().agent_display_name
    assert body["agency_name"] == "Test Homes"


def test_agency_contact_round_trips_and_blank_resets(api):
    settings = get_settings()
    body = _reset_all(api)
    assert body["agency_phone"] == settings.agency_phone
    assert body["agency_address"] == settings.agency_address
    body = api.patch(
        "/api/agent-config",
        json={"agency_phone": "01900000000", "agency_address": "Road 2, Banani, Dhaka"},
    ).json()
    assert body["agency_phone"] == "01900000000"
    assert body["agency_address"] == "Road 2, Banani, Dhaka"
    resolved = agent_config_service.load()
    assert resolved.agency_phone == "01900000000"
    assert "01900000000" in build_system_prompt(_inbound(), resolved)
    # Blank = back to the env default.
    body = api.patch("/api/agent-config", json={"agency_phone": "  "}).json()
    assert body["agency_phone"] == settings.agency_phone
    assert body["agency_address"] == "Road 2, Banani, Dhaka"


def test_reasoning_effort_null_is_the_server_default(api):
    settings = get_settings()
    body = _reset_all(api)
    assert body["reasoning_effort"] is None
    assert body["reasoning_effort_default"] == settings.llm_reasoning_effort
    assert agent_config_service.load().reasoning_effort == settings.llm_reasoning_effort

    body = api.patch("/api/agent-config", json={"reasoning_effort": "low"}).json()
    assert body["reasoning_effort"] == "low"
    assert agent_config_service.load().reasoning_effort == "low"

    assert api.patch("/api/agent-config", json={"reasoning_effort": "lots"}).status_code == 422


def test_incoming_call_identity_follows_config():
    db = SessionLocal()
    try:
        row = agent_config_repo.get_or_create(db)
        agent_config_repo.update(db, row, {"assistant_name": None, "agency_name": "Config Realty"})
        resolved = agent_config_service.resolve(agent_config_repo.get(db))
    finally:
        db.close()
    assert resolved.agency_name == "Config Realty"
    assert resolved.assistant_name == get_settings().agent_display_name


def test_chunk_overlap_must_be_below_size(api):
    response = api.patch("/api/agent-config", json={"chunk_size": 100, "chunk_overlap": 100})
    assert response.status_code == 422


# --- secrets -------------------------------------------------------------------------


def test_api_key_round_trip(api, encryption_key):
    response = api.patch("/api/agent-config", json={"api_key": "sk-or-test-123"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["has_api_key"] is True
    assert "sk-or-test-123" not in response.text

    db = SessionLocal()
    try:
        stored = agent_config_repo.get(db).api_key_encrypted
        assert stored and stored != "sk-or-test-123"
        assert decrypt_secret(stored) == "sk-or-test-123"
        assert agent_config_service.resolve(agent_config_repo.get(db)).api_key == "sk-or-test-123"
    finally:
        db.close()

    # Omitted keeps the key; "" clears it.
    assert api.patch("/api/agent-config", json={"temperature": 0.2}).json()["has_api_key"] is True
    assert api.patch("/api/agent-config", json={"api_key": ""}).json()["has_api_key"] is False


def test_undecryptable_key_falls_back_to_env(api, encryption_key, monkeypatch):
    api.patch("/api/agent-config", json={"api_key": "sk-or-old"})
    # Key rotated -> the saved token can't be read any more.
    monkeypatch.setattr(get_settings(), "settings_encryption_key", Fernet.generate_key().decode())
    db = SessionLocal()
    try:
        resolved = agent_config_service.resolve(agent_config_repo.get(db))
    finally:
        db.close()
    assert resolved.api_key == get_settings().openrouter_api_key


def test_saving_api_key_without_encryption_key_is_400(api, no_encryption_key):
    response = api.patch("/api/agent-config", json={"api_key": "sk-or-test"})
    assert response.status_code == 400
    assert "SETTINGS_ENCRYPTION_KEY" in response.json()["detail"]
    assert api.get("/api/agent-config").json()["encryption_available"] is False


# --- template validation -----------------------------------------------------------


@pytest.mark.parametrize(
    "field, template, problem",
    [
        ("prompt_identity_rules", "You are {name}.", "Unknown placeholder {name}"),
        ("prompt_identity_rules", "You are {agent_name.upper}.", "attribute or index"),
        ("prompt_identity_rules", "You are {agent_name[0]}.", "attribute or index"),
        ("prompt_identity_rules", "You are {agent_name!r}.", "conversion"),
        ("prompt_identity_rules", "You are {agent_name:>10}.", "format spec"),
        ("prompt_identity_rules", "Hello {}.", "positional"),
        ("prompt_identity_rules", "A JSON example: {", "Literal braces must be doubled"),
        ("greeting_inbound", "Greet {client_name}.", "Unknown placeholder {client_name}"),
        ("greeting_coldcall", "Greet {current_date}.", "Unknown placeholder {current_date}"),
        # The viewing's placeholders are for the follow-up greeting only.
        ("greeting_coldcall", "About {viewing_time}.", "Unknown placeholder {viewing_time}"),
        ("greeting_followup", "Greet {current_date}.", "Unknown placeholder {current_date}"),
    ],
)
def test_invalid_templates_are_422(api, field, template, problem):
    response = api.patch("/api/agent-config", json={field: template})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail.startswith(f"{field}:")
    assert problem in detail


def test_valid_templates_are_saved(api):
    body = api.patch(
        "/api/agent-config",
        json={
            "prompt_identity_rules": "You are {agent_name} of {agency_name}. Use {{braces}}.",
            "greeting_coldcall": "Say hi to {client_name} from {agency_name}.",
            "greeting_followup": "Ask {client_name} about {property} on {viewing_time}.",
        },
    ).json()
    assert body["prompt_is_default"] is False
    assert body["greeting_coldcall_is_default"] is False
    assert body["greeting_followup_is_default"] is False
    assert body["greeting_followup"] == "Ask {client_name} about {property} on {viewing_time}."
    assert body["greeting_inbound_is_default"] is True


def test_followup_greeting_defaults_until_saved(api):
    body = api.get("/api/agent-config").json()
    assert body["greeting_followup_is_default"] is True
    assert "{viewing_time}" in body["greeting_followup"]


def test_reset_prompt_and_default_text_store_null(api):
    api.patch("/api/agent-config", json={"prompt_identity_rules": "You are {agent_name}."})
    body = api.post("/api/agent-config/reset-prompt").json()
    assert body["prompt_is_default"] is True
    # Saving the default text verbatim keeps tracking the default.
    body = api.patch(
        "/api/agent-config", json={"prompt_identity_rules": DEFAULT_IDENTITY_AND_RULES}
    ).json()
    assert body["prompt_is_default"] is True


# --- prompt building -----------------------------------------------------------------


def test_build_system_prompt_without_config_uses_defaults(api):
    _reset_all(api)
    prompt = build_system_prompt(_inbound())
    assert f"You are {get_settings().agent_display_name}" in prompt
    assert knowledge_scope_text(agent_config_service.resolve(None), False) in prompt
    assert "search_knowledge_base" not in prompt


def test_build_system_prompt_with_config():
    config = agent_config_service.resolve(None)
    config.assistant_name = "Nadia"
    config.agency_name = "Test Homes"
    config.prompt_identity_rules = "You are {agent_name} at {agency_name}. Today is {current_date}."
    prompt = build_system_prompt(_inbound(), config)
    assert prompt.startswith("You are Nadia at Test Homes. Today is ")
    # No {knowledge_scope} in the custom prompt -> appended automatically.
    assert knowledge_scope_text(config, False) in prompt
    assert "CURRENT CALL" in prompt


def test_knowledge_scope_changes_when_rag_tool_available():
    config = agent_config_service.resolve(None)
    config.agency_name = "Test Homes"
    off = build_system_prompt(_inbound(), config)
    on = build_system_prompt(_inbound(), config, rag_tool_available=True)
    assert knowledge_scope_text(config, False) in off
    assert knowledge_scope_text(config, False) not in on
    assert knowledge_scope_text(config, True) in on
    assert "search_knowledge_base" in on
    assert "Test Homes" in on


def test_invalid_stored_template_falls_back_to_default():
    # Bypasses the API's validation, like a row edited by hand.
    db = SessionLocal()
    try:
        row = agent_config_repo.get_or_create(db)
        agent_config_repo.update(
            db, row, {"prompt_identity_rules": "Hi {secret.attr}", "greeting_inbound": "Hi {"}
        )
        config = agent_config_service.resolve(agent_config_repo.get(db))
    finally:
        db.close()
    prompt = build_system_prompt(_inbound(), config)
    assert "Hi {secret" not in prompt
    assert "SCOPE" in prompt
    values = {"agent_name": "A", "agency_name": "B"}
    assert render_template("greeting_inbound", config.greeting_inbound, values) == (
        DEFAULT_GREETING_INBOUND.format(**values)
    )


# --- options -----------------------------------------------------------------------------


def test_settings_shim_is_gone(api):
    assert api.get("/api/settings/voice").status_code == 404


def test_options_list_defaults(api):
    body = api.get("/api/agent-config/options").json()
    assert {m["id"] for m in body["embedding_models"]} == {
        "google/gemini-embedding-2",
        "openai/text-embedding-3-large",
    }
    assert "client_name" in body["placeholders"]["greeting_coldcall"]
    assert {"property", "viewing_time"} <= set(body["placeholders"]["greeting_followup"])
    assert "knowledge_scope" in body["placeholders"]["prompt_identity_rules"]
    for gone in ("llm_providers", "llm_models", "stt_tts_providers", "elevenlabs_voices", "quick_reply_models"):
        assert gone not in body


# --- auth -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method, path",
    [
        ("get", "/api/agent-config"),
        ("patch", "/api/agent-config"),
        ("get", "/api/agent-config/options"),
        ("post", "/api/agent-config/reset-prompt"),
    ],
)
def test_agent_config_routes_need_auth(anon_api, method, path):
    kwargs = {"json": {}} if method in {"patch", "post"} else {}
    assert getattr(anon_api, method)(path, **kwargs).status_code == 401


def test_a_stored_template_with_the_retired_language_placeholder_still_renders():
    db = SessionLocal()
    try:
        row = agent_config_repo.get_or_create(db)
        agent_config_repo.update(
            db, row, {"prompt_identity_rules": "You are {agent_name}. Speak {default_language}."}
        )
        config = agent_config_service.resolve(agent_config_repo.get(db))
    finally:
        db.close()
    prompt = build_system_prompt(_inbound(), config)
    assert prompt.startswith("You are ")
    assert "Speak Bangla." in prompt
    assert "{default_language}" not in prompt


def test_saving_the_retired_language_placeholder_again_is_422(api):
    response = api.patch(
        "/api/agent-config", json={"prompt_identity_rules": "Speak {default_language}."}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail.startswith("prompt_identity_rules:")
    assert "Unknown placeholder {default_language}" in detail


def test_call_switches_round_trip_and_ignore_null(api):
    body = api.patch("/api/agent-config", json={"barge_in_enabled": True, "speaker_filter": "diarization"}).json()
    assert body["barge_in_enabled"] is True and body["speaker_filter"] == "diarization"
    for choice in ("isolation", "off"):
        body = api.patch("/api/agent-config", json={"speaker_filter": choice}).json()
        assert body["barge_in_enabled"] is True and body["speaker_filter"] == choice
        assert agent_config_service.load().speaker_filter == choice
    assert api.patch("/api/agent-config", json={"speaker_filter": None}).json()["speaker_filter"] == "off"
    assert api.patch("/api/agent-config", json={"speaker_filter": "both"}).status_code == 422
    assert agent_config_service.resolve(None).speaker_filter == "diarization"


def test_quick_replies_are_on_until_switched_off(api):
    assert agent_config_service.resolve(None).quick_replies_enabled is True
    assert api.get("/api/agent-config").json()["quick_replies_enabled"] is True
    body = api.patch("/api/agent-config", json={"quick_replies_enabled": False}).json()
    assert body["quick_replies_enabled"] is False
    assert agent_config_service.load().quick_replies_enabled is False
    # null leaves it alone, and the Jev switch does not touch it
    body = api.patch("/api/agent-config", json={"quick_replies_enabled": None, "jev_enabled": True}).json()
    assert (body["quick_replies_enabled"], body["jev_enabled"]) == (False, True)


def test_the_jev_pipeline_is_off_until_switched_on(api):
    assert agent_config_service.resolve(None).jev_enabled is False
    model = "anthropic/claude-haiku-5.5"
    body = api.patch("/api/agent-config", json={"jev_enabled": True, "quick_line_model": model}).json()
    assert (body["jev_enabled"], body["quick_line_model"]) == (True, model)
    assert api.patch("/api/agent-config", json={"jev_enabled": None}).json()["jev_enabled"] is True
    assert agent_config_service.load().quick_line_model == model
    assert api.patch("/api/agent-config", json={"quick_line_model": "x/y"}).status_code == 422
    body = api.patch("/api/agent-config", json={"jev_enabled": False, "quick_line_model": None}).json()
    assert (body["jev_enabled"], body["quick_line_model"]) == (False, None)
