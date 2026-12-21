"""Settings apply, the VRAM slot plan and slot building (revoice.settings_apply). Fakes only: no model loads, no GPU."""

import threading
import time
import wave
from io import BytesIO
from types import SimpleNamespace as NS

import pytest
from voicebot.catalog import Entry
from voicebot.config import Settings

from reapp.services.agent_config_service import ResolvedAgentConfig
from revoice.persist import MetricsDispatcher
from revoice.settings_apply import (APOLOGY_TEXT, DRAIN_END_TEXT, Applier, AppliedSettings, SlotBuilder,
                                    from_config, service_settings, slot_limit, slot_mb, slot_overrides)
from revoice.slots import SlotPool
from revoice.speech_text import to_speech

STT = Entry(slug="r-stt", kind="stt", role="final", engine="faster_whisper", model="m", device="cuda",
            family="faster-whisper", vram_mb=1500)
STT_RT = Entry(slug="nemotron-rt", kind="stt", role="realtime", engine="sherpa", model="m", device="cpu",
               family="nemotron", streaming=True)
F5 = Entry(slug="r-f5", kind="tts", role=None, engine="worker", model="m", device="cuda", family="f5", vram_mb=3000,
           label="Farhan F5")
FISH = Entry(slug="fish-s2-pro", kind="tts", role=None, engine="fish", model="m", device="cuda", family="fish",
             vram_mb=19800)
CLOUD = Entry(slug="gpt-6-luna", kind="llm", role=None, engine="openrouter", model="m", device="cpu",
              family="openrouter")
GEMMA = Entry(slug="gemma", kind="llm", role=None, engine="llamacpp", model="m", device="cuda", family="gemma",
              vram_mb=7000)
QWEN = Entry(slug="qwen", kind="llm", role=None, engine="llamacpp", model="m", device="cuda", family="qwen",
             vram_mb=7000)
ENTRIES = [STT, STT_RT, F5, FISH, CLOUD, GEMMA, QWEN]
ENV = Settings.load(env={"STT_FINAL": "r-stt", "TTS_MODEL": "r-f5", "LLM_MODEL": "gpt-6-luna"})
GPU = 32607


def cfg(**kw) -> ResolvedAgentConfig:
    base = dict(assistant_name="a", agency_name="b", prompt_identity_rules=None, greeting_inbound=None,
                greeting_coldcall=None, llm_model=None, temperature=None, max_output_tokens=None, api_key="")
    return ResolvedAgentConfig(**{**base, **kw})


def applied(**kw) -> AppliedSettings:
    return from_config(cfg(**kw), ENV)


class FakeSession:
    def __init__(self, slot_id: int, settings: AppliedSettings, log: list | None = None) -> None:
        self.slot_id, self.settings, self.closed, self.log = slot_id, settings, False, log

    def close(self) -> None:
        self.closed = True
        if self.log is not None:
            self.log.append(("close", self.slot_id, self.settings.tts_model))


def cat_mb(s: AppliedSettings) -> int:
    """One slot's catalog VRAM (TTS + final STT), as the applier counts it."""
    return sum(e.vram_mb or 0 for e in ENTRIES if (e.kind, e.slug) in (("tts", s.tts_model), ("stt", s.stt_model)))


def budget_mb(s: AppliedSettings, gpu: int) -> int:
    llm = next((e for e in ENTRIES if e.kind == "llm" and e.slug == s.llm_model and e.engine == "llamacpp"), None)
    return gpu - (llm.vram_mb if llm is not None else 0) - 2048


class FakeCall:
    """A slot's call controller: hang_up speaks its line and the socket then releases the slot."""

    def __init__(self, pool: SlotPool, slot) -> None:
        self.pool, self.slot, self.hung = pool, slot, []

    def hang_up(self, text: str, reason: str) -> None:
        self.hung.append((text, reason))
        threading.Thread(target=self.pool.release, args=(self.slot,)).start()


class Harness:
    def __init__(self, size: int = 3, gpu: int = GPU, drain_timeout_s: float = 5.0, **saved) -> None:
        self.saved = cfg(**saved)
        self.builds: list[FakeSession] = []
        self.fail = False
        self.gate: threading.Event | None = None
        self.restarts: list[str] = []
        self.synth_calls: list = []
        self.gpu = gpu
        self.log: list = []          # ("build"|"close", slot id, tts model), in order
        self.violations: list = []   # builds that would not have fit beside the sessions still loaded
        self.real_factor = 1.0       # the GPU's real use over the catalog's (nvidia-smi sees the real one)
        self.measure = False         # pass free_mb (nvidia-smi) to the applier
        start = from_config(self.saved, ENV)
        self.shared = NS(entries=list(ENTRIES), settings=ENV, llm_server=None)
        self.pool = SlotPool(lambda i, v: self.build(i, start), size)
        self.applier = Applier(self.pool, self.shared, ENV, lambda: self.saved, applied=start, build=self.build,
                               synthesize=self.synthesize, restart_llm=lambda shared, s: self.restarts.append(s.llm_model),
                               gpu_total_mb=gpu, drain_timeout_s=drain_timeout_s, hangup_wait_s=2.0, poll_s=0.01,
                               free_mb=lambda: self.free() if self.measure else None,
                               list_refs=lambda entry, entries: [{"id": "ref-" + entry.slug}],
                               load_entries=lambda: ENTRIES + [Entry(slug="r-new", kind="tts", role=None,
                                                                     engine="worker", model="m", device="cuda",
                                                                     family="f5", vram_mb=3000)])

    def used(self) -> int:
        llm = next((e for e in ENTRIES if e.kind == "llm" and e.slug == self.saved.llm_model
                    and e.engine == "llamacpp"), None)
        live = sum(cat_mb(b.settings) for b in self.builds if not b.closed)
        return int(live * self.real_factor) + (llm.vram_mb if llm is not None else 0)

    def free(self) -> int:
        return self.gpu - self.used()

    def build(self, slot_id: int, settings: AppliedSettings) -> FakeSession:
        if self.measure and self.used() + cat_mb(settings) * self.real_factor > self.gpu:
            self.violations.append(("oom", slot_id, settings.tts_model))
        if self.gate is not None:
            self.gate.wait(5)
        live = sum(cat_mb(b.settings) for b in self.builds if not b.closed)
        if live + cat_mb(settings) > budget_mb(settings, self.gpu):
            self.violations.append((slot_id, settings.tts_model, live))
        self.log.append(("build", slot_id, settings.tts_model))
        if self.fail:
            raise RuntimeError("load failed")
        session = FakeSession(slot_id, settings, self.log)
        self.builds.append(session)
        return session

    def synthesize(self, session, text: str, settings: AppliedSettings) -> bytes:
        self.synth_calls.append((session, text, settings))
        return b"RIFF-fake"

    def states(self) -> list[str]:
        return [s["state"] for s in self.pool.status()["slots"]]

    def versions(self) -> list[int]:
        return [s.version for s in self.pool.slots]


@pytest.fixture
def h():
    harness = Harness()
    yield harness
    harness.applier.close()


def wait_for(cond, timeout=3.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return cond()


# ---------- settings ----------

def test_from_config_null_uses_env_defaults():
    s = applied()
    assert s == AppliedSettings(stt_model="r-stt", tts_model="r-f5", tts_ref=None, tts_fast=True, nfe_step=16,
                                sh_voices=("Farhan", "Lina"), llm_model="gpt-6-luna", reasoning="off",
                                temperature=0.7, max_tokens=256)


def test_from_config_saved_values():
    s = applied(stt_model="s2", tts_model="t2", tts_ref="/refs/Sonya.wav", tts_fast=False, tts_nfe_step=32,
                tts_sh_voices="Sonya, Lina", llm_model="gemma", reasoning_effort="high", temperature=0.2,
                max_output_tokens=400, api_key="sk-or-secret")
    assert (s.stt_model, s.tts_model, s.tts_ref, s.tts_fast, s.nfe_step) == ("s2", "t2", "/refs/Sonya.wav", False, 32)
    assert (s.sh_voices, s.llm_model, s.reasoning, s.temperature, s.max_tokens) == (("Sonya", "Lina"), "gemma",
                                                                                     "high", 0.2, 400)
    assert s.api_key == "sk-or-secret" and "sk-or-secret" not in repr(s)
    assert applied(tts_sh_voices="").sh_voices == ()
    assert applied(reasoning_effort="minimal").reasoning == "off"


def test_slot_overrides_and_service_settings():
    o = slot_overrides(applied(tts_ref="Sonya", llm_model="gemma", api_key="k"))
    assert o == {"stt_final": "r-stt", "tts_model": "r-f5", "tts_ref": "Sonya", "tts_sh_voices": ("Farhan", "Lina"),
                 "llm_model": "gemma", "llm_reasoning": "off", "llm_temperature": 0.7, "llm_max_tokens": 256,
                 "openrouter_api_key": "k"}
    s = service_settings(ENV)
    assert (s.llama_parallel, s.llama_port, s.llama_container) == (3, 8092, "realestate-llama")
    assert service_settings(ENV, 2).llama_parallel == 2   # one llama.cpp slot per call slot (VOICE_SLOTS)
    assert service_settings(ENV, 5).llama_parallel == 5


# ---------- slot plan ----------

def test_slot_limit_f5_is_3():
    assert slot_limit(ENTRIES, applied(), 32607) == 3


def test_slot_limit_fish_is_1():
    assert slot_limit(ENTRIES, applied(tts_model="fish-s2-pro"), 32607) == 1


def test_slot_limit_never_zero():
    assert slot_limit(ENTRIES, applied(tts_model="fish-s2-pro", llm_model="gemma"), 8000) == 1


def test_slot_limit_counts_the_local_llm_and_max_slots():
    # (32607 - 7000 - 2048) // (19800 + 1500) = 1; F5: // 4500 = 5, capped
    assert slot_limit(ENTRIES, applied(tts_model="fish-s2-pro", llm_model="gemma"), 32607) == 1
    assert slot_limit(ENTRIES, applied(llm_model="gemma"), 32607) == 3
    assert slot_limit(ENTRIES, applied(llm_model="gemma"), 32607, max_slots=2) == 2
    assert slot_limit(ENTRIES, applied(llm_model="gemma"), 16000) == 1   # 6952 // 4500


# ---------- apply ----------

def test_apply_rebuilds_idle_now(h):
    old = list(h.builds)
    h.saved = cfg(temperature=0.3)
    h.gate = threading.Event()
    result = h.applier.apply()
    assert result["version"] == 2 and result["pending_version"] == 2
    assert wait_for(lambda: "loading" in h.states())
    h.gate.set()
    h.applier.wait()
    assert h.states() == ["idle"] * 3 and h.versions() == [2, 2, 2]
    assert [s.session.settings.temperature for s in h.pool.slots] == [0.3] * 3
    assert all(s.closed for s in old)
    status = h.applier.status()
    assert status["pending_version"] is None and status["last_error"] is None and status["slot_limit"] == 3


def test_apply_defers_busy_slots(h):
    a, b = h.pool.acquire(), h.pool.acquire()
    h.saved = cfg(temperature=0.3)
    h.applier.apply()
    h.applier.wait()
    assert h.versions() == [1, 1, 2] and h.states() == ["in_call", "in_call", "idle"]
    assert h.applier.status()["pending_version"] == 2
    old_a = a.session
    h.pool.release(a)
    h.applier.wait()
    assert a.version == 2 and a.state == "idle" and a.session.settings.temperature == 0.3 and old_a.closed
    h.pool.release(b)
    h.applier.wait()
    assert h.versions() == [2, 2, 2] and h.applier.status()["pending_version"] is None


def test_gguf_switch_drains():
    h = Harness(llm_model="gemma")
    try:
        a = h.pool.acquire()
        h.saved = cfg(llm_model="qwen")
        h.applier.apply()
        assert h.pool.draining is True and h.pool.acquire() is None
        time.sleep(0.2)
        assert h.restarts == [] and h.versions() == [1, 1, 1]   # nothing switches while the call runs
        h.pool.release(a)
        assert wait_for(lambda: not h.pool.draining)
        h.applier.wait()
        assert h.restarts == ["qwen"] and h.versions() == [2, 2, 2]
        assert all(s.session.settings.llm_model == "qwen" for s in h.pool.slots)
    finally:
        h.applier.close()


def test_drain_timeout_ends_calls():
    h = Harness(llm_model="gemma", drain_timeout_s=0.1)
    try:
        a = h.pool.acquire()
        a.call = call = FakeCall(h.pool, a)
        h.saved = cfg(llm_model="qwen")
        h.applier.apply()
        h.applier.wait()
        assert call.hung == [(DRAIN_END_TEXT, "model_switch")]
        assert h.restarts == ["qwen"] and h.versions() == [2, 2, 2] and not h.pool.draining
    finally:
        h.applier.close()


def test_cloud_llm_change_does_not_drain(h):
    h.saved = cfg(llm_model="gpt-other")
    h.applier.apply()
    assert h.pool.draining is False
    h.applier.wait()
    assert h.restarts == []


def test_failed_rebuild_keeps_old(h):
    old = [s.session for s in h.pool.slots]
    h.fail = True
    h.saved = cfg(temperature=0.3)
    h.applier.apply()
    h.applier.wait()
    assert [s.session for s in h.pool.slots] == old and not any(s.closed for s in old)
    assert h.states() == ["idle"] * 3 and h.versions() == [1, 1, 1]
    status = h.applier.status()
    assert "load failed" in status["last_error"] and status["pending_version"] == 2


def test_heavier_tts_shrinks_the_pool_and_lighter_grows_it(h):
    busy = h.pool.acquire()
    h.saved = cfg(tts_model="fish-s2-pro")
    h.applier.apply()
    h.applier.wait()
    assert h.applier.status()["slot_limit"] == 1
    assert [s.id for s in h.pool.slots] == [0]             # idle extras retired now, the busy one stays
    h.pool.release(busy)
    h.applier.wait()
    assert len(h.pool.slots) == 1 and h.pool.slots[0].version == 2
    assert h.pool.slots[0].session.settings.tts_model == "fish-s2-pro"
    h.saved = cfg()
    h.applier.apply()
    h.applier.wait()
    assert [s.id for s in h.pool.slots] == [0, 1, 2] and h.versions() == [3, 3, 3]


def test_a_slot_released_needing_a_rebuild_is_rebuilt(h):
    slot = h.pool.acquire()
    old = slot.session
    slot.needs_rebuild = True
    h.pool.release(slot)
    h.applier.wait()
    assert slot.session is not old and old.closed and h.states()[slot.id] == "idle" and not slot.needs_rebuild


def test_extra_busy_slot_is_retired_on_release(h):
    slots = [h.pool.acquire() for _ in range(3)]
    h.saved = cfg(tts_model="fish-s2-pro")
    h.applier.apply()
    h.applier.wait()
    assert len(h.pool.slots) == 3
    for slot in slots:
        h.pool.release(slot)
        h.applier.wait()
    assert len(h.pool.slots) == 1 and h.pool.slots[0].version == 2
    assert sum(1 for s in h.builds if s.closed) == 3



# ---------- VRAM: never load a slot beside sessions it does not fit with ----------

def test_a_rebuild_frees_the_old_session_first_when_both_do_not_fit():
    h = Harness(size=1, tts_model="fish-s2-pro")
    try:
        old = h.pool.slots[0].session
        h.saved = cfg(tts_model="fish-s2-pro", tts_ref="ref-b")
        h.applier.apply()
        h.applier.wait()
        assert h.violations == [] and old.closed
        assert h.log[-2:] == [("close", 0, "fish-s2-pro"), ("build", 0, "fish-s2-pro")]
        assert h.states() == ["idle"] and h.versions() == [2]
        assert h.pool.slots[0].session.settings.tts_ref == "ref-b"
    finally:
        h.applier.close()


def test_a_tts_model_change_frees_the_old_session_first_even_when_both_fit():
    h = Harness(size=1, tts_model="fish-s2-pro")
    try:
        h.saved = cfg()   # back to F5: 1 Fish + 1 F5 slot would fit, but a model change never loads beside
        h.applier.apply()
        h.applier.wait()
        assert ("close", 0, "fish-s2-pro") in h.log
        assert h.log.index(("close", 0, "fish-s2-pro")) < h.log.index(("build", 0, "r-f5"))
        assert [s.id for s in h.pool.slots] == [0, 1, 2] and h.versions() == [2, 2, 2] and h.violations == []
    finally:
        h.applier.close()


def test_a_failed_build_after_freeing_leaves_the_slot_failed_and_a_later_apply_fixes_it():
    h = Harness(size=1, tts_model="fish-s2-pro")
    try:
        h.fail = True
        h.saved = cfg(tts_model="fish-s2-pro", tts_ref="ref-b")
        h.applier.apply()
        h.applier.wait()
        assert h.states() == ["failed"] and h.pool.slots[0].session is None
        assert "load failed" in h.applier.status()["last_error"] and h.pool.acquire() is None
        h.fail = False
        h.saved = cfg(tts_model="fish-s2-pro", tts_ref="ref-c")
        h.applier.apply()
        h.applier.wait()
        assert h.states() == ["idle"] and h.versions() == [3] and h.violations == []
    finally:
        h.applier.close()


def test_a_queued_rebuild_of_an_extra_slot_is_retired_not_built(h):
    # The VM case: a released slot's rebuild was queued when a heavier TTS was applied; it loaded Fish beside two
    # F5 slots and ran the GPU out of memory.
    a, b = h.pool.acquire(), h.pool.acquire()
    h.saved = cfg(temperature=0.3)
    h.applier.apply()
    h.applier.wait()
    blocker = threading.Event()
    h.applier._jobs.submit(blocker.wait, 5)
    h.pool.release(a)                        # its rebuild queues behind the blocker
    h.saved = cfg(tts_model="fish-s2-pro")
    h.applier.apply()
    blocker.set()
    h.applier.wait()
    assert [m for kind, _, m in h.log if kind == "build"].count("fish-s2-pro") == 0   # b still holds F5
    h.pool.release(b)
    h.applier.wait()
    assert [m for kind, _, m in h.log if kind == "build"].count("fish-s2-pro") == 1
    assert len(h.pool.slots) == 1 and h.pool.slots[0].version == 3 and h.violations == []
    assert h.pool.slots[0].session.settings.tts_model == "fish-s2-pro"


def test_a_build_that_cannot_fit_beside_a_busy_slot_waits_for_its_release():
    # Fish + the local Gemma leave no room for an F5 slot beside the busy Fish one until that call ends.
    h = Harness(size=1, tts_model="fish-s2-pro", llm_model="gemma")
    try:
        busy = h.pool.acquire()
        h.saved = cfg(llm_model="gemma")     # F5: 3 slots, but not beside the busy Fish slot
        h.applier.apply()
        h.applier.wait()
        assert [s.id for s in h.pool.slots] == [0] and h.violations == []
        assert h.applier.status()["pending_version"] == 2
        h.pool.release(busy)
        h.applier.wait()
        assert [s.id for s in h.pool.slots] == [0, 1, 2] and h.versions() == [2, 2, 2] and h.violations == []
        assert h.applier.status()["pending_version"] is None
    finally:
        h.applier.close()



def test_catalog_entries_without_a_vram_figure_count_the_measured_family_defaults():
    # The real catalog has vram_mb 0 for F5 runs and the Whisper STT, and 20000 for Fish (it peaks at 22 GB).
    f5 = Entry(slug="r-f5x", kind="tts", role=None, engine="worker", model="m", device="cuda", family="f5", vram_mb=0)
    stt = Entry(slug="r-sttx", kind="stt", role="final", engine="faster_whisper", model="m", device="cuda",
                family="faster-whisper", vram_mb=0)
    fish = Entry(slug="fish-x", kind="tts", role=None, engine="fish", model="m", device="cuda", family="fish",
                 vram_mb=20000)
    entries = [f5, stt, fish, CLOUD, GEMMA]
    assert slot_mb(entries, applied(tts_model="r-f5x", stt_model="r-sttx")) == 3400 + 2000
    assert slot_mb(entries, applied(tts_model="fish-x", stt_model="r-sttx")) == 22000 + 2000
    assert slot_limit(entries, applied(tts_model="fish-x", stt_model="r-sttx"), GPU) == 1
    assert slot_limit(entries, applied(tts_model="r-f5x", stt_model="r-sttx", llm_model="gemma"), GPU) == 3


def test_a_build_waits_while_the_gpu_really_has_no_room_though_the_catalog_says_it_fits():
    # The catalog fits an F5 slot beside the busy Fish one; the real GPU (nvidia-smi) does not.
    h = Harness(size=1, tts_model="fish-s2-pro")
    try:
        h.measure, h.real_factor = True, 1.3
        busy = h.pool.acquire()
        h.saved = cfg()
        h.applier.apply()
        h.applier.wait()
        assert [s.id for s in h.pool.slots] == [0] and h.violations == []
        assert h.applier.status()["pending_version"] == 2
        h.pool.release(busy)
        h.applier.wait()
        assert [s.id for s in h.pool.slots] == [0, 1, 2] and h.versions() == [2, 2, 2] and h.violations == []
    finally:
        h.applier.close()


def test_a_slot_that_cannot_load_for_lack_of_free_memory_says_so():
    h = Harness(size=1)
    try:
        h.measure, h.real_factor = True, 1.0
        h.gpu_hog = 30000
        h.free = lambda: 1000   # another process holds the GPU
        h.saved = cfg(temperature=0.3)
        h.applier.apply()
        h.applier.wait()
        assert h.versions() == [1] and "free GPU memory" in h.applier.status()["last_error"]
        assert h.states() == ["idle"] and not h.pool.slots[0].session.closed   # kept: closing it would not make room
    finally:
        h.applier.close()


# ---------- preview ----------

def test_preview_uses_an_idle_slot_with_the_draft(h):
    seen = []
    h.synthesize = lambda session, text, settings: seen.append((session, text, settings, h.states())) or b"WAV"
    h.applier._synthesize = h.synthesize
    assert h.applier.preview(None, {"tts_ref": "r1", "tts_nfe_step": 24}) == b"WAV"
    session, text, settings, states = seen[0]
    assert text.startswith("আসসালামু আলাইকুম") and settings.tts_ref == "r1" and settings.nfe_step == 24
    assert "preview" in states and h.states() == ["idle"] * 3


def test_preview_draft_model_drops_the_saved_ref():
    h = Harness(tts_ref="old-ref")
    try:
        h.applier.preview("হ্যালো", {"tts_model": "fish-s2-pro"})
        settings = h.synth_calls[0][2]
        assert settings.tts_model == "fish-s2-pro" and settings.tts_ref is None
        with pytest.raises(ValueError):
            h.applier.preview(None, {"tts_model": "nope"})
        with pytest.raises(ValueError):
            h.applier.preview(None, {"tts_nfe_step": "many"})
    finally:
        h.applier.close()


# ---------- slot building ----------

def _wav() -> bytes:
    buf = BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b"\x00\x00" * 100)
    return buf.getvalue()


def test_llm_failure_plays_apology_clip(tmp_path):
    """Each slot synthesizes the apology once at build and hands it to its session with one LLM retry; the session
    plays that clip when a reply's LLM fails twice (voicebot test_llm_failing_twice_plays_the_apology_clip)."""
    calls, configured, synthesized = [], [], []

    def build_slot(shared, **kw):
        calls.append(kw)
        return NS(stream=NS(name="stream"), apology_clip=None, apology_text="Sorry", llm_retries=0,
                  close=lambda: None)

    shared = NS(entries=ENTRIES, settings=ENV)
    builder = SlotBuilder(shared, tmp_path, build_slot=build_slot,
                          configure=lambda stream, s, entries: configured.append((stream.name, s.tts_ref)),
                          synthesize=lambda stream, text: synthesized.append(text) or _wav())
    session = builder(1, applied(tts_ref="Sonya"))
    kw = calls[0]
    assert kw["logs_dir"] == tmp_path / "slot-1" and kw["rag"] is False and kw["shop"] is None
    assert kw["tts_text_hook"] is to_speech and kw["overrides"] == slot_overrides(applied(tts_ref="Sonya"))
    assert isinstance(kw["metrics_sink"], MetricsDispatcher) and kw["metrics_sink"] is builder.dispatcher(1)
    assert configured == [("stream", "Sonya")] and synthesized == [to_speech(APOLOGY_TEXT)]
    path = tmp_path / "slot-1" / "apology.wav"
    assert session.apology_clip == (APOLOGY_TEXT, path) and path.read_bytes() == _wav()
    assert session.apology_text == APOLOGY_TEXT and session.llm_retries == 1
    # A rebuilt slot keeps its dispatcher: the call controller holds it.
    builder(1, applied())
    assert calls[1]["metrics_sink"] is kw["metrics_sink"]


def test_slot_build_survives_a_failed_apology_clip(tmp_path):
    def synthesize(stream, text):
        raise RuntimeError("tts down")

    builder = SlotBuilder(NS(entries=ENTRIES, settings=ENV), tmp_path,
                          build_slot=lambda shared, **kw: NS(stream=None, apology_clip=None, apology_text="",
                                                             llm_retries=0, close=lambda: None),
                          configure=lambda *a: None, synthesize=synthesize)
    session = builder(0, applied())
    assert session.apology_clip is None and session.apology_text == APOLOGY_TEXT


def test_clip_record_dir_is_per_slot(tmp_path):
    calls = []
    env = Settings.load(env={"CLIP_RECORD_DIR": str(tmp_path / "clips")})
    builder = SlotBuilder(NS(entries=ENTRIES, settings=env), tmp_path,
                          build_slot=lambda shared, **kw: calls.append(kw) or NS(stream=None, close=lambda: None),
                          configure=lambda *a: None, synthesize=lambda stream, text: _wav())
    builder(2, applied())
    assert calls[0]["overrides"]["clip_record_dir"] == tmp_path / "clips" / "slot-2"
