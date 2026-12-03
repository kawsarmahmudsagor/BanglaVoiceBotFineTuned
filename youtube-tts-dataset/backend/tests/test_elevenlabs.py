"""ElevenLabs Scribe client: key rotation, retries, request shape (spec 2026-12-03 ElevenLabs §4.1-4.2)."""
import json

import httpx
import pytest

from ytds.pipeline.elevenlabs import ElevenLabsClient, ElevenLabsExhausted, ElevenLabsFailed

WORDS = [{"type": "word", "text": "আমি", "start": 0.1, "end": 0.4},
         {"type": "spacing", "text": " ", "start": 0.4, "end": 0.5},
         {"type": "word", "text": "যাই।", "start": 0.5, "end": 0.9}]
OK = {"language_code": "ben", "text": "আমি যাই।", "words": WORDS}


def _client(script, keys=("k1", "k2", "k3")):
    """script: key -> list of (status, json body); the last entry repeats. Returns (client, seen keys)."""
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        key = req.headers["xi-api-key"]
        seen.append(key)
        steps = script[key]
        status, body = steps.pop(0) if len(steps) > 1 else steps[0]
        return httpx.Response(status, json=body)

    return ElevenLabsClient(list(keys), transport=httpx.MockTransport(handler), sleep=lambda s: None), seen


def _words(r):
    return [w["text"] for w in r]


def test_rotates_on_402():
    c, seen = _client({"k1": [(402, {"detail": {"status": "insufficient_credits"}})], "k2": [(200, OK)]})
    assert _words(c.transcribe(b"flac")) == ["আমি", "যাই।"]
    assert c.status()["exhausted"] == 1
    seen.clear()
    c.transcribe(b"flac")
    assert seen == ["k2"]


def test_401_quota_is_exhausted():
    c, _ = _client({"k1": [(401, {"detail": {"code": "quota_exceeded", "message": "This request exceeds your quota"}})],
                    "k2": [(200, OK)]})
    c.transcribe(b"flac")
    assert (c.status()["exhausted"], c.status()["dead"]) == (1, 0)


def test_401_invalid_is_dead():
    c, seen = _client({"k1": [(401, {"detail": {"code": "invalid_api_key", "message": "Invalid API key"}})],
                       "k2": [(200, OK)]})
    c.transcribe(b"flac")
    assert (c.status()["exhausted"], c.status()["dead"]) == (0, 1)
    assert seen == ["k1", "k2"]


def test_429_retried_same_key():
    c, seen = _client({"k1": [(429, {}), (429, {}), (200, OK)]})
    c.transcribe(b"flac")
    assert seen == ["k1", "k1", "k1"]


def test_5xx_persistent_fails():
    c, seen = _client({"k1": [(500, {"detail": "boom"})]})
    with pytest.raises(ElevenLabsFailed):
        c.transcribe(b"flac")
    assert len(seen) == 4
    assert c.status()["exhausted"] == 0 and c.available


def test_all_exhausted_raises():
    c, seen = _client({k: [(402, {})] for k in ("k1", "k2", "k3")})
    with pytest.raises(ElevenLabsExhausted):
        c.transcribe(b"flac")
    assert not c.available
    assert c.status() == {"keys": 3, "exhausted": 3, "dead": 0, "model": "scribe_v3"}
    seen.clear()
    with pytest.raises(ElevenLabsExhausted):
        c.transcribe(b"flac")
    assert seen == []


def test_request_fields():
    got = {}

    def handler(req: httpx.Request) -> httpx.Response:
        got["url"] = str(req.url)
        got["key"] = req.headers["xi-api-key"]
        got["body"] = req.read()
        return httpx.Response(200, json=OK)

    c = ElevenLabsClient(["k1"], transport=httpx.MockTransport(handler), sleep=lambda s: None)
    c.transcribe(b"FLACDATA")
    assert got["url"] == "https://api.elevenlabs.io/v1/speech-to-text"
    assert got["key"] == "k1"
    body = got["body"].decode("latin-1")
    for name, value in (("model_id", "scribe_v3"), ("language_code", "ben"), ("timestamps_granularity", "word"),
                        ("tag_audio_events", "false"), ("diarize", "false")):
        assert f'name="{name}"\r\n\r\n{value}\r\n' in body
    assert 'name="file"' in body and "FLACDATA" in body


def test_key_never_in_error_text():
    secret = "sk_SECRET123"
    c, _ = _client({secret: [(400, {"detail": {"message": "bad audio", "key": secret}})]}, keys=(secret,))
    with pytest.raises(ElevenLabsFailed) as e:
        c.transcribe(b"flac")
    assert secret not in str(e.value)
    assert "bad audio" in str(e.value)
    assert secret not in json.dumps(c.status())
