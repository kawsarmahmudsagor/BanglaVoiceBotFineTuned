"""OpenRouter cloud STT (voicebot.bn.openrouter_stt): a fake urlopen stands in for the HTTP API."""
import base64
import io
import json
import urllib.error
import wave

import numpy as np
import pytest

import voicebot.stt  # noqa: F401  (registers the engine, as the server does)
from voicebot.bn import openrouter_stt
from voicebot.bn.openrouter_stt import OpenRouterSTTEngine, transcribe_wav, wav_bytes
from voicebot.catalog import load_catalog
from voicebot.config import REPO_ROOT
from voicebot.stt import entry_kwargs
from RealtimeSTT.transcription_engines.base import TranscriptionEngineConfig, TranscriptionEngineError
from RealtimeSTT.transcription_engines.factory import create_transcription_engine


class Resp(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *a): return False


class Opener:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return Resp(json.dumps(r).encode())

    def body(self, i=-1):
        return json.loads(self.requests[i].data.decode())


def http_error(code, msg="nope"):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(json.dumps({"error": {"message": msg}}).encode()))


CONFIG = TranscriptionEngineConfig(model="fish-audio/transcribe-2-pro:free", engine_options={})
AUDIO = (np.sin(np.linspace(0, 200, 16000)) * 0.5).astype(np.float32)


def entry():
    return {e.slug: e for e in load_catalog(REPO_ROOT / "server" / "voicebot" / "catalog.toml")}[
        "fish-transcribe-2-pro-free"]


def test_catalog_entry_builds_recorder_kwargs():
    e = entry()
    assert (e.kind, e.role, e.engine, e.language, e.device) == ("stt", "final", "openrouter", "bn", "cpu")
    kw = entry_kwargs(e)
    assert kw["transcription_engine"] == "openrouter" and kw["model"] == "fish-audio/transcribe-2-pro:free"


def test_factory_creates_the_engine(monkeypatch):
    monkeypatch.setattr(openrouter_stt, "_api_key", lambda: "sk-test")
    assert openrouter_stt.register()
    assert isinstance(create_transcription_engine("openrouter", CONFIG), OpenRouterSTTEngine)


def test_missing_key_fails_the_load(monkeypatch):
    monkeypatch.setattr(openrouter_stt, "_api_key", lambda: "")
    with pytest.raises(TranscriptionEngineError, match="OPENROUTER_API_KEY"):
        OpenRouterSTTEngine(CONFIG)


def test_wav_bytes_is_16k_mono_pcm16():
    with wave.open(io.BytesIO(wav_bytes(AUDIO))) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (16000, 1, 2, 16000)


def test_transcribe_sends_bangla_wav_and_returns_text():
    op = Opener({"text": " আমি ভাত খাই। ", "usage": {"seconds": 1.0}})
    eng = OpenRouterSTTEngine(CONFIG, api_key="sk-test", opener=op)
    eng.warmup(AUDIO)                                      # no request
    res = eng.transcribe(AUDIO, language="bn")
    assert res.text == "আমি ভাত খাই।" and res.info.language == "bn" and res.metadata["usage"] == {"seconds": 1.0}
    req = op.requests[0]
    assert len(op.requests) == 1 and req.full_url == "https://openrouter.ai/api/v1/audio/transcriptions"
    assert req.get_header("Authorization") == "Bearer sk-test"
    body = op.body()
    assert body["model"] == "fish-audio/transcribe-2-pro:free" and body["language"] == "bn"
    assert body["input_audio"]["format"] == "wav" and base64.b64decode(body["input_audio"]["data"])[:4] == b"RIFF"


def test_provider_sort_in_json_body_and_omitted_when_empty(monkeypatch):
    monkeypatch.delenv("OPENROUTER_PROVIDER_SORT", raising=False)
    op = Opener({"text": "ঠিক আছে"})
    OpenRouterSTTEngine(CONFIG, api_key="sk-test", opener=op).transcribe(AUDIO, language="bn")
    assert op.body()["provider"] == {"sort": "throughput"}
    op = Opener({"text": "ঠিক আছে"})
    transcribe_wav("m", "k", b"RIFF", opener=op)
    assert "provider" not in op.body()
    op = Opener({"text": "x"})
    transcribe_wav("m", "k", b"RIFF", opener=op, provider_sort="price")
    assert op.body()["provider"] == {"sort": "price"}
    monkeypatch.setenv("OPENROUTER_PROVIDER_SORT", "off")
    op = Opener({"text": "x"})
    OpenRouterSTTEngine(CONFIG, api_key="sk-test", opener=op).transcribe(AUDIO, language="bn")
    assert "provider" not in op.body()


def test_rate_limit_retried_once_then_engine_error(monkeypatch):
    monkeypatch.setattr(openrouter_stt.time, "sleep", lambda s: None)
    op = Opener(http_error(429), {"text": "ঠিক আছে"})
    assert transcribe_wav("m", "k", b"RIFF", opener=op)["text"] == "ঠিক আছে" and len(op.requests) == 2
    eng = OpenRouterSTTEngine(CONFIG, api_key="k", opener=Opener(http_error(429, "limit"), http_error(429, "limit")))
    with pytest.raises(TranscriptionEngineError, match="HTTP 429: limit"):
        eng.transcribe(AUDIO, language="bn")


def test_bad_request_not_retried():
    op = Opener(http_error(400, "unsupported language"))
    with pytest.raises(RuntimeError, match="HTTP 400: unsupported language"):
        transcribe_wav("m", "k", b"RIFF", opener=op, retry_wait_s=0)
    assert len(op.requests) == 1
