"""Shared parts + per-slot sessions (voicebot.slot_parts, real-estate spec §4): several VoiceSessions over one LLM.

Fakes only: no model loads, no GPU, no llama-server."""
import json
from types import SimpleNamespace as NS

import pytest

from voicebot import slot_parts
from voicebot.catalog import Entry
from voicebot.config import Settings
from voicebot.slot_parts import ExternalServer, SharedParts, build_shared, build_slot

STT = Entry(slug="whisper-turbo-bn", kind="stt", role="final", engine="faster_whisper", model="m", device="cuda",
            family="faster-whisper")
TTS = Entry(slug="indicf5", kind="tts", role=None, engine="worker", model="m", device="cuda", family="f5")
TTS_X = Entry(slug="r-x", kind="tts", role=None, engine="worker", model="m2", device="cuda", family="f5")
LLM = Entry(slug="qwen3-5-9b", kind="llm", role=None, engine="llamacpp", model="unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
            device="cuda", family="qwen")
ENV = {"LLM_BACKEND": "llamacpp", "LLAMA_AUTOSTART": "true", "AUDIO_IO": "browser", "STT_FINAL": "whisper-turbo-bn",
       "STT_REALTIME": "off", "TTS_MODEL": "indicf5", "LLM_MODEL": "qwen3-5-9b", "TRANSLIT": "false",
       "WORD_ALIGN": "false"}


class FakeRecorder:
    def __init__(self, slug): self.slug, self.shut = slug, False
    def shutdown(self): self.shut = True
    def abort(self): pass


class FakeEngine:
    def get_voices(self): return [NS(name="v")]
    def get_stream_info(self): return (None, 1, 24000)


class FakeStream:
    def __init__(self, slug): self.slug, self.engine, self.shut = slug, FakeEngine(), False
    def shutdown(self): self.shut = True
    def stop(self): pass
    def is_playing(self): return False


class FakeServer:
    instances = []
    def __init__(self, settings, *, model=None, **kw):
        self.model, self.starts, self.closes = model, 0, 0
        FakeServer.instances.append(self)
    def start(self): self.starts += 1
    def close(self): self.closes += 1


class FakeGpu:
    def __init__(self): self.starts = self.stops = 0
    def start(self): self.starts += 1
    def stop(self): self.stops += 1
    def latest(self): return {}


@pytest.fixture
def fakes(monkeypatch):
    """Recorder and TTS factories that load nothing; the TTS entries each slot asked for."""
    tts_loaded = []
    monkeypatch.setattr("voicebot.stt.make_recorder", lambda s, final, realtime, **kw: FakeRecorder(final.slug))
    monkeypatch.setattr("voicebot.tts.make_tts", lambda s, entry=None, **kw: tts_loaded.append(entry.slug) or FakeStream(entry.slug))
    monkeypatch.setattr("voicebot.tts.warm_up", lambda stream: None)
    monkeypatch.setattr("voicebot.web._build_word_aligner", lambda s: None)
    monkeypatch.setattr("voicebot.web._build_rag", lambda s, on_event: None)
    FakeServer.instances = []
    return tts_loaded


def shared_parts(server=None, entries=(STT, TTS, TTS_X, LLM), **env):
    return SharedParts(settings=Settings.load(env={**ENV, **env}), entries=list(entries), llm_entry=LLM,
                       llm_server=server, gpu=FakeGpu(), translit=None)


def test_two_slots_have_separate_backends_and_logs(fakes, tmp_path):
    shared = shared_parts(FakeServer(None))
    a = build_slot(shared, logs_dir=tmp_path / "a", rag=False)
    b = build_slot(shared, logs_dir=tmp_path / "b", rag=False)
    try:
        assert a.backend is not b.backend and a.stream is not b.stream and a.models is not b.models
        assert a.audio.recorder is not b.audio.recorder and a.stt_stream is not b.stt_stream
        a.metrics_sink({"turn_id": 1, "source": "typed", "spans": {}, "marks": {}, "reply": "a"})
        b.metrics_sink({"turn_id": 1, "source": "typed", "spans": {}, "marks": {}, "reply": "b"})
        for name, s in (("a", a), ("b", b)):
            lines = (tmp_path / name / "turns.jsonl").read_text(encoding="utf-8").splitlines()
            assert [json.loads(x)["reply"] for x in lines] == [name]
            assert (tmp_path / name / "turns.log").is_file() and list((tmp_path / name / "turns").glob("*.log"))
            assert s.record_extras._kw["audio_dir"] == tmp_path / name / "audio"
    finally:
        a.close(); b.close()


def test_slot_close_keeps_shared(fakes, tmp_path):
    server = FakeServer(None)
    shared = shared_parts(server)
    a = build_slot(shared, logs_dir=tmp_path / "a", rag=False)
    b = build_slot(shared, logs_dir=tmp_path / "b", rag=False)
    a_rec, a_stream = a.audio.recorder, a.stream
    a.close()
    assert a_rec.shut and a_stream.shut and a.backend._closed          # the slot's own parts are closed
    assert server.closes == 0 and shared.llm_server is server and shared.gpu.stops == 0
    assert not b.backend._closed and not b.audio.recorder.shut and not b.stream.shut
    b.metrics_sink({"turn_id": 1, "source": "typed", "spans": {}, "marks": {}})
    assert (tmp_path / "b" / "turns.jsonl").is_file()
    b.close()
    shared.close()
    assert server.closes == 1 and shared.llm_server is None and shared.gpu.stops == 1


def test_slot_backend_does_not_start_server(fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(slot_parts, "LlamaServer", FakeServer)
    monkeypatch.setattr(slot_parts, "GpuSampler", FakeGpu)
    shared = build_shared(Settings.load(env={**ENV, "VOICE_RUNS_ROOT": str(tmp_path / "none")}))
    assert [s.starts for s in FakeServer.instances] == [1] and shared.llm_server is FakeServer.instances[0]
    assert shared.llm_entry.slug == "qwen3-5-9b" and shared.llm_server.model is shared.llm_entry
    slots = [build_slot(shared, logs_dir=tmp_path / str(i), rag=False) for i in range(3)]
    try:
        assert len(FakeServer.instances) == 1 and FakeServer.instances[0].starts == 1
        assert all(isinstance(s.backend._server, ExternalServer) for s in slots)
        assert all(s.backend.entry is shared.llm_entry for s in slots)
    finally:
        for s in slots:
            s.close()
    assert FakeServer.instances[0].closes == 0
    shared.close()
    assert FakeServer.instances[0].closes == 1


def test_shared_starts_no_server_for_a_cloud_llm_or_when_told(fakes, tmp_path, monkeypatch):
    monkeypatch.setattr(slot_parts, "LlamaServer", FakeServer)
    monkeypatch.setattr(slot_parts, "GpuSampler", FakeGpu)
    env = {**ENV, "VOICE_RUNS_ROOT": str(tmp_path / "none")}
    cloud = build_shared(Settings.load(env={**env, "LLM_MODEL": "gpt-6-luna", "OPENROUTER_API_KEY": "k"}))
    assert cloud.llm_entry.engine == "openrouter" and cloud.llm_server is None
    assert build_shared(Settings.load(env=env), start_llm_server=False).llm_server is None
    assert FakeServer.instances == []


def test_external_server_refuses_another_local_model():
    from voicebot.llm.base import LLMError
    s = Settings.load(env=ENV)
    ExternalServer(s, model=LLM, shared=LLM).start()
    ExternalServer(s, model=None).close()
    other = Entry(slug="gemma-4-e4b", kind="llm", role=None, engine="llamacpp", model="g", device="cuda", family="g")
    with pytest.raises(LLMError, match="qwen3-5-9b"):
        ExternalServer(s, model=other, shared=LLM).start()


def test_overrides_pick_models(fakes, tmp_path):
    slot = build_slot(shared_parts(), logs_dir=tmp_path, overrides={"tts_model": "r-x"}, rag=False)
    try:
        assert fakes == ["r-x"] and slot.models.current["tts"] == "r-x" and slot.stream.slug == "r-x"
        assert slot.models.current["llm"] == "qwen3-5-9b"
    finally:
        slot.close()


def test_metrics_sink_gets_every_record_after_the_slot_logs(fakes, tmp_path):
    seen = []
    def sink(record):
        seen.append((record["turn_id"], (tmp_path / "a" / "turns.jsonl").is_file()))
    a = build_slot(shared_parts(), logs_dir=tmp_path / "a", rag=False, metrics_sink=sink)
    def boom(record): raise RuntimeError("sink failed")
    b = build_slot(shared_parts(), logs_dir=tmp_path / "b", rag=False, metrics_sink=boom)
    try:
        a.metrics_sink({"turn_id": 7, "source": "typed", "spans": {}, "marks": {}})
        assert seen == [(7, True)]                       # the slot's own log was written first
        b.metrics_sink({"turn_id": 8, "source": "typed", "spans": {}, "marks": {}})   # does not raise
        b.metrics_sink({"turn_id": 9, "source": "typed", "spans": {}, "marks": {}})
        turns = (tmp_path / "b" / "turns.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(x)["turn_id"] for x in turns] == [8, 9]
    finally:
        a.close(); b.close()


def test_tools_executor_and_tts_hook_reach_the_session(fakes, tmp_path):
    shop = NS(schemas=lambda: [], call=lambda name, args: {})
    hook = lambda text: text
    slot = build_slot(shared_parts(TOOLS_ENABLED="true"), logs_dir=tmp_path, shop=shop, tts_text_hook=hook, rag=False)
    try:
        assert slot.shop is shop and slot.tools_enabled and slot.tts_text_hook is hook and slot.rag is None
    finally:
        slot.close()


def test_build_session_keeps_owning_the_server(fakes, tmp_path, monkeypatch):
    """The playground: one slot over shared parts with no shared server; its backend starts (and on an LLM switch
    restarts) llama-server itself, and its close() also closes the shared parts."""
    from voicebot import web
    from voicebot.llm.llama_server import LlamaServer
    monkeypatch.setattr(slot_parts, "GpuSampler", FakeGpu)
    monkeypatch.setattr(slot_parts, "LlamaServer", FakeServer)       # build_shared must not start one
    monkeypatch.setattr(web, "LOGS_DIR", tmp_path)
    started = []
    monkeypatch.setattr("voicebot.llm.llamacpp_backend.LlamaCppBackend.start", lambda self: started.append(self))
    session = web.build_session(Settings.load(env={**ENV, "VOICE_RUNS_ROOT": str(tmp_path / "none")}))
    gpu = session.record_extras._kw["gpu"]
    assert FakeServer.instances == [] and started == [session.backend]
    assert session.backend._server_factory is LlamaServer and session.backend.switchable
    assert session.record_extras._kw["audio_dir"] == tmp_path / "audio" and gpu.starts == 1
    session.metrics_sink({"turn_id": 1, "source": "typed", "spans": {}, "marks": {}})
    assert (tmp_path / "turns.jsonl").is_file() and (tmp_path / "turns.log").is_file()
    session.close()
    assert session.backend._closed and gpu.stops >= 1
