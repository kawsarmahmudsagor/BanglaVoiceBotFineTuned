import httpx
import pytest
from sqlalchemy import text

from reapp.api.deps import get_voice_internal
from reapp.db.session import SessionLocal
from reapp.main import app
from reapp.repositories import agent_config_repo
from reapp.services.voice_internal import VoiceBusy, VoiceError, VoiceInternal, VoiceUnavailable

_VOICE_COLUMNS = ("stt_model", "tts_model", "tts_ref", "tts_fast", "tts_nfe_step", "tts_sh_voices", "llm_model")

CATALOG = [
    {"slug": "r-5af3e11f", "kind": "stt"},
    {"slug": "r-30a9e238", "kind": "tts"},
    {"slug": "gpt-6-luna", "kind": "llm"},
]


class FakeVoice:
    def __init__(self, *, down: bool = False, busy: bool = False):
        self.down = down
        self.busy = busy
        self.applied = 0

    def _up(self):
        if self.down:
            raise VoiceUnavailable("connection refused")

    def catalog(self):
        self._up()
        return CATALOG

    def refs(self, model):
        self._up()
        return [{"name": "greeting.wav", "model": model}]

    def rescan(self):
        self._up()
        return CATALOG

    def apply(self):
        self._up()
        self.applied += 1
        return {"version": self.applied}

    def learn_words(self):
        self.learned = getattr(self, "learned", 0) + 1

    def status(self):
        self._up()
        return {"slots": 3}

    def preview(self, text, draft):
        self._up()
        if self.busy:
            raise VoiceBusy("All voice slots are busy")
        return b"RIFF" + (text or "").encode() + str(sorted(draft)).encode()


@pytest.fixture
def voice():
    fake = FakeVoice()
    app.dependency_overrides[get_voice_internal] = lambda: fake
    yield fake
    app.dependency_overrides.pop(get_voice_internal, None)


@pytest.fixture
def voice_down():
    fake = FakeVoice(down=True)
    app.dependency_overrides[get_voice_internal] = lambda: fake
    yield fake
    app.dependency_overrides.pop(get_voice_internal, None)


@pytest.fixture(autouse=True)
def _restore_voice_columns():
    db = SessionLocal()
    try:
        agent_config_repo.get_or_create(db)
        snapshot = dict(
            db.execute(text(f"select {', '.join(_VOICE_COLUMNS)} from agent_config")).mappings().one()
        )
    finally:
        db.close()
    yield
    db = SessionLocal()
    try:
        sets = ", ".join(f"{col} = :{col}" for col in _VOICE_COLUMNS)
        db.execute(text(f"update agent_config set {sets}"), snapshot)
        db.commit()
    finally:
        db.close()


def test_save_unknown_tts_slug_422(api, voice):
    response = api.patch("/api/agent-config", json={"tts_model": "r-nope"})
    assert response.status_code == 422
    assert response.json()["detail"].startswith("tts_model:")
    assert voice.applied == 0


def test_slug_of_the_wrong_kind_is_422(api, voice):
    # An STT slug is not a TTS model.
    response = api.patch("/api/agent-config", json={"tts_model": "r-5af3e11f"})
    assert response.status_code == 422
    assert api.patch("/api/agent-config", json={"stt_model": "r-nope"}).status_code == 422
    assert api.patch("/api/agent-config", json={"llm_model": "r-nope"}).status_code == 422


def test_save_calls_apply(api, voice):
    response = api.patch(
        "/api/agent-config",
        json={"stt_model": "r-5af3e11f", "tts_model": "r-30a9e238", "llm_model": "gpt-6-luna",
              "tts_fast": True, "tts_nfe_step": 16},
    )  # fmt: skip
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["stt_model"], body["tts_model"], body["llm_model"]) == (
        "r-5af3e11f", "r-30a9e238", "gpt-6-luna",
    )  # fmt: skip
    assert body["tts_fast"] is True and body["tts_nfe_step"] == 16
    assert body["warning"] is None
    assert voice.applied == 1


def test_catalog_entry_without_kind_does_not_match(api, voice, monkeypatch):
    monkeypatch.setattr(voice, "catalog", lambda: [{"slug": "r-kindless"}])
    response = api.patch("/api/agent-config", json={"tts_model": "r-kindless"})
    assert response.status_code == 422


def test_changing_the_tts_model_resets_its_reference(api, voice):
    api.patch("/api/agent-config", json={"tts_model": "r-30a9e238", "tts_ref": "greeting.wav"})
    body = api.patch("/api/agent-config", json={"tts_model": None}).json()
    assert body["tts_ref"] is None
    body = api.patch("/api/agent-config", json={"tts_ref": "greeting.wav"}).json()
    assert body["tts_ref"] == "greeting.wav"


def test_save_with_voice_down_is_allowed_with_a_warning(api, voice_down):
    response = api.patch("/api/agent-config", json={"tts_model": "r-whatever"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["tts_model"] == "r-whatever"
    assert "not checked" in body["warning"]


def test_save_without_model_fields_skips_the_catalog(api, voice_down):
    body = api.patch("/api/agent-config", json={"temperature": 0.3}).json()
    assert body["warning"] is None


def test_catalog_503_when_voice_down(api, voice_down):
    response = api.get("/api/voice/catalog")
    assert response.status_code == 503
    assert response.json() == {"detail": "Voice service is not running"}
    for method, path in (("get", "/api/voice/status"), ("post", "/api/voice/rescan"),
                         ("get", "/api/voice/refs?model=m"), ("post", "/api/voice/preview")):  # fmt: skip
        kwargs = {"json": {}} if method == "post" else {}
        assert getattr(api, method)(path, **kwargs).status_code == 503, path


def test_admin_routes_proxy_the_voice_service(api, voice):
    assert api.get("/api/voice/catalog").json() == CATALOG
    assert api.get("/api/voice/refs", params={"model": "r-30a9e238"}).json()[0]["model"] == "r-30a9e238"
    assert api.post("/api/voice/rescan").json() == CATALOG
    assert api.get("/api/voice/status").json() == {"slots": 3}
    preview = api.post("/api/voice/preview", json={"text": "হ্যালো", "draft": {"tts_fast": True}})
    assert preview.status_code == 200
    assert preview.headers["content-type"] == "audio/wav"
    assert preview.content.startswith(b"RIFF")


def test_busy_preview_is_409_with_the_voice_message(api, voice):
    voice.busy = True
    response = api.post("/api/voice/preview", json={})
    assert response.status_code == 409
    assert response.json() == {"detail": "All voice slots are busy"}


@pytest.mark.parametrize(
    "method, path",
    [
        ("get", "/api/voice/catalog"),
        ("get", "/api/voice/refs?model=m"),
        ("post", "/api/voice/rescan"),
        ("get", "/api/voice/status"),
        ("post", "/api/voice/preview"),
    ],
)
def test_voice_admin_routes_need_auth(anon_api, voice, method, path):
    kwargs = {"json": {}} if method == "post" else {}
    assert getattr(anon_api, method)(path, **kwargs).status_code == 401


# --- VoiceInternal itself ---------------------------------------------------------------


def _client(handler) -> VoiceInternal:
    return VoiceInternal("http://voice.test", "secret", transport=httpx.MockTransport(handler))


def test_voice_internal_sends_the_token_and_parses_json():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, dict(request.url.params), request.headers["x-internal-token"]))
        return httpx.Response(200, json=[{"slug": "a"}])

    client = _client(handler)
    assert client.catalog() == [{"slug": "a"}]
    client.refs("m1")
    client.apply()
    assert seen == [
        ("GET", "/internal/catalog", {}, "secret"),
        ("GET", "/internal/tts/refs", {"model": "m1"}, "secret"),
        ("POST", "/internal/apply", {}, "secret"),
    ]


def test_voice_internal_preview_returns_wav_bytes_and_maps_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/internal/preview":
            body = request.read()
            assert b'"draft"' in body
            return httpx.Response(200, content=b"RIFFwav")
        return httpx.Response(500, json={"detail": "boom"})

    client = _client(handler)
    assert client.preview(None, {"tts_fast": True}) == b"RIFFwav"
    with pytest.raises(VoiceError, match="boom"):
        client.status()


def test_voice_internal_409_and_connect_errors():
    def busy(request: httpx.Request) -> httpx.Response:
        return httpx.Response(409, json={"detail": "All voice slots are busy"})

    with pytest.raises(VoiceBusy, match="All voice slots are busy"):
        _client(busy).preview("x", {})

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(VoiceUnavailable):
        _client(refuse).catalog()


def test_the_app_reuses_one_voice_client_and_closes_it():
    from reapp.services.voice_internal import close_shared_voice_internal

    close_shared_voice_internal()
    first = get_voice_internal()
    assert get_voice_internal() is first
    assert not first._client.is_closed
    close_shared_voice_internal()
    assert first._client.is_closed
    # A later request gets a fresh, open client.
    second = get_voice_internal()
    assert second is not first and not second._client.is_closed
    close_shared_voice_internal()


def test_app_shutdown_closes_the_shared_voice_client():
    from fastapi.testclient import TestClient

    from reapp.services.voice_internal import close_shared_voice_internal

    close_shared_voice_internal()
    client = get_voice_internal()
    with TestClient(app):
        pass  # lifespan startup, then shutdown
    assert client._client.is_closed
