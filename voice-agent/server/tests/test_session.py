import logging, threading, time
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from voicebot.conversation import Conversation
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.session import APOLOGY, VoiceSession, is_noise
from voicebot.timing import TurnTimer
from voicebot.rag.embedders import EmbedderError
from voicebot.rag.library import RagSettings
from voicebot.rag.service import EMPTY, RagError, Retrieval
from voicebot.rag.store import Hit


# ---------- fakes ----------

class FakeRecorder:
    """Like RealtimeSTT: text() returns the next transcript (firing on_stop first, like VAD
    ending the utterance, then 'transcribing' for 20 ms) or waits until abort().
    abort() wakes one waiting text(); with no text() running it blocks forever, like
    RealtimeSTT's abort_recording() when the recorder was left in 'transcribing'."""
    def __init__(self):
        self.texts, self.aborted, self.on_stop = [], False, None
        self._abort = threading.Event()
        self._lock = threading.Lock()
        self.active = self.max_active = 0
        self.hang_on_idle_abort = False
    def text(self):
        with self._lock:
            self.active += 1; self.max_active = max(self.max_active, self.active)
        try:
            while True:
                if self.texts:
                    t = self.texts.pop(0)
                    if self.on_stop: self.on_stop()
                    time.sleep(0.02)
                    return t
                if self._abort.is_set():
                    self._abort.clear(); return ""
                time.sleep(0.005)
        finally:
            with self._lock: self.active -= 1
    @property
    def waiting(self): return self.active > 0
    def abort(self):
        self.aborted = True
        if self.hang_on_idle_abort and self.active == 0:
            threading.Event().wait()          # never returns
        self._abort.set()


class FakeStream:
    def __init__(self):
        self.it, self.fed_text, self.consumed, self.stopped = None, None, [], False
        self.engine = NS(voice=None)
        self.engine.set_voice = lambda n: setattr(self.engine, "voice", n)
    def feed(self, x):
        if isinstance(x, str): self.fed_text = x; x = iter([x])
        self.it, self.consumed, self.stopped = x, [], False
    def text(self): return "".join(self.consumed)
    def stop(self):
        self.stopped = True
        time.sleep(getattr(self, "stop_delay", 0))


class FakeAudio:
    output_format = {"sample_rate": 24000}
    def __init__(self): self.log, self.recorder, self.sink = [], None, None
    def mute_input(self, muted): self.log.append(f"mute:{muted}")
    def cut(self): self.cuts = getattr(self, "cuts", 0) + 1
    def set_sink(self, s): self.sink = s
    def on_client_audio(self, data): pass
    def set_recorder(self, r): self.recorder = r
    def set_output_format(self, fmt): self.output_format = fmt
    pcm = None            # what play_pcm (the call greeting) sent
    def play_pcm(self, pcm, on_first_audio):
        self.log.append("pcm"); self.pcm = pcm; on_first_audio()
        return len(pcm) / (2 * self.output_format.get("sample_rate", 24000))
    play_seconds = None   # BrowserAudio returns the seconds of audio it sent to the browser
    word_times = None     # what on_words reports per sentence (None: the engine gave no word times)
    def play(self, stream, on_first_audio, on_sentence=None, on_words=None):
        self.log.append("play"); first = True
        for i, chunk in enumerate(stream.it):
            stream.consumed.append(chunk)
            if on_sentence: on_sentence(chunk, i * 0.5)   # each chunk stands in for one sentence
            if on_words: on_words(chunk, self.word_times, (i + 1) * 0.5)
            if first: on_first_audio(); first = False
            if stream.stopped: break
        return self.play_seconds


class FakeBackend:
    name, model_label = "fake", "fake-model"
    def __init__(self):
        self.chunks, self.calls, self.gate, self.error = ["Hello", " there."], [], None, None
    def stream(self, messages, params, stop_event):
        self.calls.append((messages, params))
        if self.error: raise self.error
        for i, c in enumerate(self.chunks):
            if stop_event.is_set(): return
            yield c
            if self.gate is not None and i == 0:
                while not self.gate.wait(0.01):
                    if stop_event.is_set(): return
    def start(self): pass
    def close(self): pass


class FakeRag:
    def __init__(self):
        self.settings, self.result, self.error, self.updates = RagSettings(enabled=True), EMPTY, None, []
        self.queries, self.update_error = [], None
    def retrieve(self, q):
        self.queries.append(q)
        if self.error: raise self.error
        return self.result
    def update(self, patch):
        if self.update_error: raise self.update_error
        self.updates.append(patch)
    def config_event(self): return {"type": "rag_config"}
    def status_event(self): return {"type": "rag_status"}


def wait_for(pred, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v: return v
        time.sleep(0.01)
    pytest.fail("condition not met in time")

def types(events): return [e["type"] for e in events]


# ---------- fixtures ----------

@pytest.fixture
def events(): return []
@pytest.fixture
def conv(): return Conversation("SYS", 10)
@pytest.fixture
def stream(): return FakeStream()
@pytest.fixture
def audio(): return FakeAudio()
@pytest.fixture
def recorder(): return FakeRecorder()
@pytest.fixture
def backend(): return FakeBackend()
@pytest.fixture
def timer(): return TurnTimer()
@pytest.fixture
def sink(): return []

INFO = {"llm_backend": "llamacpp", "audio_io": "browser", "model_label": "fake-model",
        "stt_model": "small.en", "stt_device": "cuda", "stt_compute_type": "int8", "stt_silence_sec": 0.6}

@pytest.fixture
def make(backend, audio, stream, conv, recorder, events, timer, sink):
    made = []
    def _make(**extra):
        audio.recorder = recorder
        # The real recorder marks these through stt.timing_callbacks (Task 8).
        recorder.on_stop = lambda: (timer.mark("speech_end"), timer.mark("endpoint"), timer.mark("stt_start"))
        s = VoiceSession(backend=backend, audio=audio, stream=stream, conversation=conv,
                         params=GenerationParams(0.7, 0.8, 256), voice="af_heart", voices=["af_heart", "am_adam"],
                         info=INFO, timer=timer, metrics_sink=sink.append, ack_timeout=0.05, **extra)
        s.attach(events.append, lambda b: None); made.append(s); return s
    yield _make
    if backend.gate is not None: backend.gate.set()
    for s in made: s.close()

@pytest.fixture
def session(make): return make()

@pytest.fixture
def rag(): return FakeRag()

@pytest.fixture
def rag_session(make, rag): return make(rag=rag)

@pytest.fixture
def session_with_texts(request, make, recorder):
    recorder.texts = list(request.node.get_closest_marker("texts").args[0]); return make()

@pytest.fixture
def gated_session(make, backend):
    backend.gate = threading.Event(); return make()

@pytest.fixture
def failing_session(make, backend):
    backend.error = LLMError("down"); return make()


# ---------- tests ----------

def test_is_noise():
    assert all(is_noise(t) for t in ["", "  ", ".", "You.", "you", "a", "I"])
    assert not any(is_noise(t) for t in ["Hi", "What time is it?", "young"])
    # Bengali vowel signs are not isalpha(): "yes" and "no" were dropped, and so were bare numbers
    assert not any(is_noise(t) for t in ["জি", "না", "হ্যাঁ", "01712345678", "২৫০০০", "২"])
    assert is_noise("হ") and is_noise("।")

def test_typed_turn_event_order_and_history(session, events, conv):
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: types(events)[-1:] == ["status"] and events[-1]["state"] == "idle")
    assert types(events)[:3] == ["user_transcript", "status", "assistant_delta"] and events[1]["state"] == "thinking"
    assert types(events)[-3:] == ["assistant_done", "metrics", "status"]
    states = [e["state"] for e in events if e["type"] == "status"]; assert states == ["thinking", "speaking", "idle"]
    done = next(e for e in events if e["type"] == "assistant_done")
    assert done == {"type": "assistant_done", "text": "Hello there.", "interrupted": False, "heard": None}
    assert conv.turns == [("Hi", "Hello there.")]
    m = next(e for e in events if e["type"] == "metrics")
    assert m["source"] == "text" and m["turn_id"] == events[0]["turn_id"] == 1 and m["interrupted"] is False
    assert m["spans"]["total_ms"] >= 0 and m["spans"]["llm_ttft_ms"] is not None and m["spans"]["stt_ms"] is None

def test_spoken_sentences_reach_the_ui_with_audio_offsets(session, events):
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_done" in types(events))
    segs = [e for e in events if e["type"] == "assistant_segment"]
    assert segs == [{"type": "assistant_segment", "turn_id": 1, "text": "Hello", "at_s": 0.0},
                    {"type": "assistant_segment", "turn_id": 1, "text": " there.", "at_s": 0.5}]
    assert types(events).index("assistant_segment") < types(events).index("assistant_done")
    words = [e for e in events if e["type"] == "assistant_words"]
    assert words == [{"type": "assistant_words", "turn_id": 1, "word_s": None, "end_s": 0.5},
                     {"type": "assistant_words", "turn_id": 1, "word_s": None, "end_s": 1.0}]
    order = [e["type"] for e in events if e["type"] in ("assistant_segment", "assistant_words")]
    assert order == ["assistant_segment", "assistant_words"] * 2     # each sentence's words follow it

def test_native_word_times_reach_the_ui(session, events):
    session.audio.word_times = [0.0, 0.2]
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_done" in types(events))
    assert next(e for e in events if e["type"] == "assistant_words")["word_s"] == [0.0, 0.2]

@pytest.mark.texts(["What time is it?"])
def test_voice_turn_metrics_and_sink(session_with_texts, sink, events):     # sink fixture: list.append
    session_with_texts.handle({"type": "start_listening"}); wait_for(lambda: sink)
    assert sink[0]["source"] == "voice" and sink[0]["marks"]["stt_done"] is not None
    assert sink[0]["stt_model"] == "small.en" and "ts" in sink[0] and "type" not in sink[0]

def test_playback_ack_only_for_current_turn(gated_session, events, timer):   # Review Focus 6
    gated_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "user_transcript" in types(events))
    gated_session.handle({"type": "playback_started", "turn_id": 99}); assert not timer.has("playback_started")
    gated_session.handle({"type": "playback_started", "turn_id": events[0]["turn_id"]}); assert timer.has("playback_started")

def test_mute_before_play_unmute_after(session, audio):
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "mute:False" in audio.log)
    assert audio.log == ["mute:True", "play", "mute:False"]

@pytest.mark.texts(["What time is it?"])
def test_voice_turn_and_stop_listening(session_with_texts, recorder, backend):
    session_with_texts.handle({"type": "start_listening"}); wait_for(lambda: backend.calls)
    assert backend.calls[0][0][-1] == {"role": "user", "content": "What time is it?"}
    session_with_texts.handle({"type": "stop_listening"}); wait_for(lambda: recorder.aborted)

@pytest.mark.texts(["", ".", "you", "a"])
def test_noise_skipped(session_with_texts, backend):
    session_with_texts.handle({"type": "start_listening"}); time.sleep(0.2); assert backend.calls == []

def test_stop_speaking_marks_interrupted_and_keeps_partial(gated_session, backend, stream, conv, events):
    gated_session.handle({"type": "send_text", "text": "Tell me"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "stop_speaking"}); backend.gate.set()
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert done["interrupted"] is True and stream.stopped and conv.turns[0][1] == done["text"] != ""

def test_stop_during_thinking_unmutes(gated_session, audio, events):          # Review Focus 2
    gated_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "mute:True" in audio.log)
    gated_session.handle({"type": "stop_speaking"}); wait_for(lambda: audio.log[-1] == "mute:False")

def test_stop_when_idle_is_noop(session, events):                            # Review Focus 2
    session.handle({"type": "stop_speaking"}); assert events == []

def test_busy(gated_session, events):
    gated_session.handle({"type": "send_text", "text": "a"}); gated_session.handle({"type": "send_text", "text": "b"})
    assert any(e["type"] == "error" and e["code"] == "busy" for e in events)

def test_empty_send_text_ignored(session, backend, events):                  # Review Focus 5
    session.handle({"type": "send_text", "text": "   "}); time.sleep(0.1); assert backend.calls == [] and events == []

def test_llm_error_apologizes_and_recovers(failing_session, stream, events, conv):  # Review Focus 4
    failing_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: events and events[-1].get("state") == "idle")
    assert any(e["type"] == "error" and e["code"] == "llm_error" for e in events) and stream.fed_text == APOLOGY
    assert {"type": "assistant_done", "text": APOLOGY, "interrupted": False, "heard": None} in events
    assert "metrics" not in types(events) and conv.turns == []

def test_update_settings_next_turn(session, backend, stream):
    session.handle({"type": "update_settings", "temperature": 0.2, "max_tokens": 100, "system_prompt": "S", "voice": "am_adam"})
    session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: backend.calls)
    msgs, params = backend.calls[0]
    assert params == GenerationParams(0.2, 0.8, 100) and msgs[0]["content"] == "S" and stream.engine.voice == "am_adam"

@pytest.mark.parametrize("patch", [{"temperature": "hot"}, {"max_tokens": 0}, {"voice": "nope"}, {"top_p": 1.5}])
def test_update_settings_rejects_invalid(session, events, patch):            # Review Focus 1
    session.handle({"type": "update_settings", "temperature": 0.1, **patch})
    assert events[-1]["code"] == "bad_settings" and session.config()["defaults"]["temperature"] == 0.7

def test_emit_after_detach_is_safe(session, events):                          # Review Focus 3
    session.detach(); session.handle({"type": "send_text", "text": "Hi"}); time.sleep(0.2); assert events == []

def test_unknown_command_and_clear(session, events, conv):
    conv.add_exchange("u", "a"); session.handle({"type": "clear"}); session.handle({"type": "dance"})
    assert conv.turns == [] and events[-1]["code"] == "bad_command"

# Per-stage timing (user request): silence end, STT done, LLM first token, TTS first audio.

@pytest.mark.texts(["What time is it?"])
def test_voice_turn_stage_spans_and_log_line(session_with_texts, events, caplog):
    caplog.set_level(logging.INFO, logger="voicebot.session")
    session_with_texts.handle({"type": "start_listening"})
    m = wait_for(lambda: next((e for e in events if e["type"] == "metrics"), None))
    sp = m["spans"]
    assert sp["stt_ms"] >= 15                     # FakeRecorder transcribes for 20 ms after endpoint
    assert sp["llm_ttft_ms"] is not None and sp["tts_first_audio_ms"] is not None and sp["perceived_ms"] >= sp["stt_ms"]
    assert m["marks"]["speech_end"] == 0 and sp["playback_ms"] is None        # no browser ack within ack_timeout
    assert sp["first_sentence_ms"] is not None and sp["tts_synth_first_ms"] is not None
    line = wait_for(lambda: next((r.getMessage() for r in caplog.records if "turn timing" in r.getMessage()), None))
    for span in ("silence_wait_ms", "stt_ms", "llm_ttft_ms", "tts_first_audio_ms", "perceived_ms"): assert span in line

def test_timer_reset_after_turn(session, events, timer):
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: events and events[-1].get("state") == "idle")
    assert not timer.has("input") and not timer.has("play_done")

def test_stop_speaking_does_not_block_and_cuts_audio(gated_session, stream, audio, events):
    # RealtimeTTS stream.stop() can block for seconds; handle() runs on the web event loop.
    stream.stop_delay = 0.5
    gated_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "assistant_delta" in types(events))
    t0 = time.monotonic(); gated_session.handle({"type": "stop_speaking"})
    assert time.monotonic() - t0 < 0.1 and audio.cuts == 1
    wait_for(lambda: stream.stopped)

def test_turn_drops_audio_left_from_a_stopped_turn(session, stream, events):
    # RealtimeTTS can leave synthesized audio of a stopped turn in engine.queue;
    # it must not play at the start of the next turn.
    import queue
    stream.engine.queue = queue.Queue(); stream.engine.queue.put(b"stale")
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: events and events[-1].get("state") == "idle")
    assert stream.engine.queue.empty()

def test_stop_silences_player_immediately_before_stream_stop(gated_session, stream, events):
    # stream.stop() lets play() reach its own cleanup, which drains the speaker buffer
    # (seconds of audio). The immediate player stop must happen first.
    order = []
    stream.player = NS(stop=lambda immediate=False: order.append(("player", immediate)))
    real_stop = stream.stop
    stream.stop = lambda: (order.append(("stream", None)), real_stop())
    gated_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "stop_speaking"}); wait_for(lambda: len(order) == 2)
    assert order == [("player", True), ("stream", None)]

def test_quick_mic_toggle_keeps_one_listener(session, recorder, backend, events):     # review #4
    session.handle({"type": "start_listening"}); wait_for(lambda: recorder.active == 1)
    session.handle({"type": "stop_listening"}); session.handle({"type": "start_listening"})
    time.sleep(0.2)
    recorder.texts.append("What time is it?"); wait_for(lambda: backend.calls)
    time.sleep(0.1)
    assert recorder.max_active == 1 and session._listening is True

def test_close_does_not_hang_on_idle_recorder_abort(session, recorder):                # review #3
    session.handle({"type": "start_listening"}); wait_for(lambda: recorder.active == 1)
    session.handle({"type": "stop_listening"}); wait_for(lambda: recorder.active == 0)
    recorder.hang_on_idle_abort = True
    t0 = time.monotonic(); session.close(); assert time.monotonic() - t0 < 3

def test_browser_turn_stays_open_until_audio_has_played(session, audio, events):       # review #2
    # Kokoro synthesizes faster than real time; the turn (muted mic, Stop enabled) must
    # last until the browser has played what it was sent.
    audio.play_seconds = 0.6
    t0 = time.monotonic(); session.handle({"type": "send_text", "text": "Hi"})
    wait_for(lambda: "assistant_done" in types(events))
    assert time.monotonic() - t0 >= 0.5 and audio.log[-1] == "mute:False"
    assert [e["state"] for e in events if e["type"] == "status"][-2:] == ["speaking", "idle"]

def test_stop_during_browser_playback_ends_turn_at_once(session, audio, events):        # review #2
    audio.play_seconds = 5.0
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "speaking" in [e.get("state") for e in events])
    time.sleep(0.1); t0 = time.monotonic(); session.handle({"type": "stop_speaking"})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert time.monotonic() - t0 < 0.5 and done["interrupted"] is True


# ---------- v2: model switching (plan Task 13) ----------

from voicebot.catalog import by_slug, load_catalog
from voicebot.config import REPO_ROOT, Settings
from voicebot.models import ModelManager

def fake_tts_stream(entry):
    s = FakeStream(); rate = 22050 if entry.slug == "piper" else 24000
    s.engine.get_stream_info = lambda: (8, 1, rate); s.slug = entry.slug
    return s

@pytest.fixture
def session_with_models(make, recorder, stream):
    pool = by_slug(load_catalog(Path(__file__).parent / "fixtures" / "en_pool.toml"))
    entries = [pool[s] for s in ("whisper-small-en", "nemotron-rt", "kokoro", "piper")]
    first = [recorder]
    rf = lambda final, realtime, **kw: first.pop() if first else FakeRecorder()
    models = ModelManager(entries, Settings.load(env={"STT_FINAL": "whisper-small-en", "TTS_MODEL": "kokoro"}), recorder_factory=rf, tts_factory=fake_tts_stream,
                          unload=lambda o: None)
    models.start(False, {})
    return make(models=models, callbacks={})

def test_select_model_busy_during_turn(gated_session, events):
    gated_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "user_transcript" in types(events))
    gated_session.handle({"type": "select_model", "role": "tts", "slug": "kokoro"})
    assert events[-1]["code"] == "busy"

def test_select_model_bad_slug(session_with_models, events):
    session_with_models.handle({"type": "select_model", "role": "stt_final", "slug": "nemotron-rt"})
    assert events[-1]["type"] == "error" and events[-1]["code"] == "bad_model"

def test_select_model_while_listening_restarts_loop(session_with_models, recorder, events):   # Review Focus 1
    session_with_models.handle({"type": "start_listening"}); wait_for(lambda: recorder.waiting)
    session_with_models.handle({"type": "select_model", "role": "stt_realtime", "slug": "nemotron-rt"})
    st = wait_for(lambda: next((e for e in events if e["type"] == "model_status" and e["state"] == "ready"), None))
    assert recorder.aborted and st["role"] == "stt_realtime" and session_with_models.audio.recorder is not recorder
    assert wait_for(lambda: session_with_models.audio.recorder.waiting)          # listening again on the new recorder

def test_switch_while_listening_loses_no_turn(session_with_models, recorder, backend, events):  # Review Focus 1
    session_with_models.handle({"type": "start_listening"}); wait_for(lambda: recorder.waiting)
    session_with_models.handle({"type": "select_model", "role": "stt_realtime", "slug": "nemotron-rt"})
    wait_for(lambda: any(e["type"] == "model_status" and e["state"] == "ready" for e in events))
    new = session_with_models.audio.recorder; wait_for(lambda: new.waiting)
    new.texts.append("What time is it?"); wait_for(lambda: "assistant_done" in types(events))
    time.sleep(0.1)
    assert len(backend.calls) == 1 and recorder.max_active == 1 and new.max_active == 1

def test_tts_switch_sends_new_output_format(session_with_models, events):     # Review Focus 4
    session_with_models.handle({"type": "select_model", "role": "tts", "slug": "piper"})   # fake stream reports 22050 Hz
    cfg = wait_for(lambda: next((e for e in events if e["type"] == "config"), None))
    assert cfg["output_format"]["sample_rate"] == 22050 and cfg["tts"] == "piper"
    assert session_with_models.stream.slug == "piper"

def test_partials_and_metrics_slugs(session_with_models, sink, events):
    session_with_models.on_partial("hel"); assert events[-1] == {"type": "user_partial", "text": "hel"}
    session_with_models.handle({"type": "send_text", "text": "x"}); wait_for(lambda: sink)
    assert sink[0]["stt_final"] == "whisper-small-en" and sink[0]["tts_model"] == "kokoro" and "runtime" in sink[0]

def test_config_has_model_fields(session_with_models):
    c = session_with_models.config()
    assert (c["stt_final"], c["stt_realtime"], c["tts"], c["gpu_total_mb"], c["llm_vram_mb"]) == \
        ("whisper-small-en", "off", "kokoro", 32607, 7000)

def test_tts_failure_reports_error_not_an_empty_turn(session, audio, events, sink):   # e2e: NLTK data missing
    # RealtimeTTS fails on its own thread (e.g. stream2sentence cannot load NLTK data) and play()
    # returns without ever reading the LLM stream. The user must see an error, and no metrics are logged.
    audio.play = lambda stream, on_first_audio, on_sentence=None, on_words=None: None
    session.handle({"type": "send_text", "text": "Hi"})
    err = wait_for(lambda: next((e for e in events if e["type"] == "error"), None))
    assert err["code"] == "tts_error" and sink == []

def test_metrics_record_keeps_transcript_and_reply(session_with_models, sink):
    session_with_models.handle({"type": "send_text", "text": "hello there"}); wait_for(lambda: sink)
    assert sink[0]["transcript"] == "hello there"
    assert sink[0]["reply"] and len(sink[0]["reply"]) == sink[0]["reply_chars"]


# ---------- v3: RAG (Task 7) ----------

def test_rag_context_sources_and_timing(rag_session, rag, backend, events, sink):
    rag.result = Retrieval([Hit("d1", "geo.txt", 0, "Canberra is the capital.", 0.82)], "[geo.txt, part 1]\nCanberra is the capital.")
    rag_session.handle({"type": "send_text", "text": "Capital?"}); wait_for(lambda: sink)
    assert "Canberra is the capital." in backend.calls[0][0][0]["content"]
    src = next(e for e in events if e["type"] == "rag_sources")
    assert src["sources"] == [{"name": "geo.txt", "chunk": 0, "score": 0.82, "preview": "Canberra is the capital."}]
    assert sink[0]["spans"]["retrieval_ms"] is not None and sink[0]["rag_chunks_used"] == 1
    assert sink[0]["rag_embedder"] == rag.settings.embedder

def test_rag_record_names_hits_and_context(rag_session, rag, sink):
    rag.result = Retrieval([Hit("d1", "geo.txt", 0, "Canberra is the capital.", 0.81234)], "[geo.txt, part 1]\nCanberra is the capital.")
    rag_session.handle({"type": "send_text", "text": "Capital?"}); wait_for(lambda: sink)
    assert sink[0]["rag_hits"] == [{"name": "geo.txt", "chunk": 0, "score": 0.812}]
    assert sink[0]["rag_context"] == rag.result.context


def test_prompt_logged_with_first_turn_and_on_change(rag_session, sink):
    rag_session.handle({"type": "send_text", "text": "A"}); wait_for(lambda: len(sink) == 1)
    rag_session.handle({"type": "send_text", "text": "B"}); wait_for(lambda: len(sink) == 2)
    first, second = sink
    assert first["system_prompt"] == "SYS" and "{context}" in first["rag_template"]
    assert "system_prompt" not in second and second["prompt_id"] == first["prompt_id"]
    rag_session.handle({"type": "update_settings", "system_prompt": "NEW"})
    wait_for(lambda: rag_session.conversation.system_prompt == "NEW")
    rag_session.handle({"type": "send_text", "text": "C"}); wait_for(lambda: len(sink) == 3)
    assert sink[2]["system_prompt"] == "NEW" and sink[2]["prompt_id"] != first["prompt_id"]


def test_rag_sources_before_llm_and_history_has_no_context(rag_session, rag, events, conv, sink):
    rag.result = Retrieval([Hit("d1", "a.txt", 2, "x" * 300, 0.7)], "[a.txt, part 3]\n" + "x" * 300)
    rag_session.handle({"type": "send_text", "text": "Q"}); wait_for(lambda: sink)
    t = types(events)
    assert t.index("rag_sources") < t.index("assistant_delta")
    src = next(e for e in events if e["type"] == "rag_sources")
    assert src["turn_id"] == 1 and len(src["sources"][0]["preview"]) == 160
    assert conv.turns == [("Q", "Hello there.")] and rag.queries == ["Q"]
    r = sink[0]
    assert r["rag_enabled"] is True and r["rag_context_chars"] == len(rag.result.context)
    assert (r["rag_top_k"], r["rag_min_score"], r["rag_max_context_chars"], r["rag_chunk_size"],
            r["rag_chunk_overlap"]) == (3, 0.5, 2000, 800, 120)
    assert "rag_error" not in r

def test_rag_empty_result_sends_no_sources(rag_session, rag, backend, events, sink):
    rag_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: sink)
    assert "rag_sources" not in types(events) and backend.calls[0][0][0]["content"] == "SYS"
    assert sink[0]["rag_chunks_used"] == 0 and sink[0]["rag_context_chars"] == 0

def test_rag_disabled_skips_retrieval(rag_session, rag, sink):
    rag.settings = RagSettings(enabled=False)
    rag_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: sink)
    assert rag.queries == [] and sink[0]["rag_enabled"] is False and sink[0]["rag_embedder"] is None
    assert sink[0]["spans"]["retrieval_ms"] is None

@pytest.mark.parametrize("fail", [False, True])
def test_rag_log_names_settings_retrieve_used(rag_session, rag, sink, fail):
    # An embedder switch that lands while retrieve() runs: the log must name the new settings.
    def retrieve(q):
        rag.settings = RagSettings(enabled=True, embedder="ollama:nomic-embed-text", top_k=5)
        if fail: raise EmbedderError("down")
        return EMPTY
    rag.retrieve = retrieve
    rag_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: sink)
    assert (sink[0]["rag_embedder"], sink[0]["rag_top_k"]) == ("ollama:nomic-embed-text", 5)
    assert sink[0]["rag_enabled"] is True and ("rag_error" in sink[0]) is fail

def test_rag_failure_still_answers(rag_session, rag, events, sink):
    rag.error = EmbedderError("Ollama not reachable at http://h")
    rag_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: sink)
    assert any(e["type"] == "error" and e["code"] == "rag_error" for e in events)
    assert sink[0]["reply"] and sink[0]["rag_error"].startswith("Ollama not reachable")

def test_update_rag_forwards_and_rejects_while_busy(rag_session, rag, events, backend):
    rag_session.handle({"type": "update_rag", "top_k": 4}); wait_for(lambda: rag.updates)
    assert rag.updates == [{"top_k": 4}]
    backend.gate = threading.Event(); rag_session.handle({"type": "send_text", "text": "x"})
    wait_for(lambda: "assistant_delta" in types(events))
    before = types(events).count("rag_config")
    rag_session.handle({"type": "update_rag", "embedder": "ollama:nomic-embed-text"})
    assert wait_for(lambda: any(e["type"] == "error" and e["code"] == "rag_busy" for e in events))
    # a fresh rag_config resyncs the RAG tab's drafts to the unchanged settings
    assert wait_for(lambda: types(events).count("rag_config") == before + 1)

def test_rag_busy_resync_runs_off_the_calling_thread(rag_session, rag, events, backend):
    threads = []
    rag.config_event = lambda: (threads.append(threading.current_thread()), {"type": "rag_config"})[1]
    backend.gate = threading.Event(); rag_session.handle({"type": "send_text", "text": "x"})
    wait_for(lambda: "assistant_delta" in types(events))
    rag_session.handle({"type": "update_rag", "top_k": 4})
    assert threads == [] or threads[0] is not threading.current_thread()
    assert wait_for(lambda: any(e["type"] == "error" and e["code"] == "rag_busy" for e in events))
    assert wait_for(lambda: len(threads) == 1 and "rag_config" in types(events))
    assert threads[0] is not threading.current_thread()

def test_update_rag_maps_errors_and_emits_config(rag_session, rag, events):
    rag.update_error = ValueError("top_k: must be between 1 and 10")
    rag_session.handle({"type": "update_rag", "top_k": 99})
    wait_for(lambda: any(e["type"] == "error" and e["code"] == "bad_settings" for e in events))
    rag.update_error = RagError("Ollama model not pulled")
    rag_session.handle({"type": "update_rag", "embedder": "ollama:x"})
    wait_for(lambda: any(e["type"] == "error" and e["code"] == "rag_error" for e in events))
    # bad values: the session sends a fresh rag_config; a failed switch: the service does (not the session)
    wait_for(lambda: types(events).count("rag_config") == 1)

def test_update_rag_without_rag_is_bad_command(session, events):
    session.handle({"type": "update_rag", "top_k": 4})
    assert events[-1]["type"] == "error" and events[-1]["code"] == "bad_command"

def test_rag_events(session, rag_session):
    assert session.rag is None and session.rag_events() == []
    assert rag_session.rag_events() == [{"type": "rag_config"}, {"type": "rag_status"}]

def test_rag_template_needs_context_placeholder(session, events):
    session.handle({"type": "update_settings", "rag_template": "no placeholder"})
    assert events[-1]["code"] == "bad_settings" and "{context}" in events[-1]["message"]

def test_rag_template_update_and_default(session, conv):
    assert session.config()["defaults"]["rag_template"] == conv.rag_template
    session.handle({"type": "update_settings", "rag_template": "Use {notes}: {context}"})
    assert conv.rag_template == "Use {notes}: {context}"
    assert session.config()["defaults"]["rag_template"] == "Use {notes}: {context}"

def test_session_without_rag_logs_rag_off(session, sink):
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: sink)
    assert sink[0]["rag_enabled"] is False and sink[0]["spans"]["retrieval_ms"] is None


# ---------- forced word alignment toggle ----------

class FakeAligner:
    def __init__(self, fail=False): self.ready, self.loads, self.fail = False, 0, fail
    def load(self):
        self.loads += 1
        if self.fail: raise RuntimeError("no weights")
        self.ready = True

def align_events(events): return [e for e in events if e["type"] == "word_align"]

def test_word_align_loads_the_model_once_then_switches_on_and_off(make, events, audio):
    fa = FakeAligner(); s = make(word_aligner=fa)
    assert s.config()["defaults"]["word_align"] is False and getattr(audio, "word_aligner", None) is None
    s.handle({"type": "update_settings", "word_align": True})
    wait_for(lambda: any(e["state"] == "ready" for e in align_events(events)))
    assert [e["state"] for e in align_events(events)] == ["loading", "ready"]
    assert audio.word_aligner is fa and s.config()["defaults"]["word_align"] is True
    s.handle({"type": "update_settings", "word_align": False})
    assert audio.word_aligner is None and align_events(events)[-1] == {"type": "word_align", "state": "off"}
    s.handle({"type": "update_settings", "word_align": True})
    wait_for(lambda: align_events(events)[-1]["state"] == "ready")
    assert fa.loads == 1 and audio.word_aligner is fa                 # already loaded: no second load

def test_word_align_load_failure_reports_and_stays_off(make, events, audio):
    s = make(word_aligner=FakeAligner(fail=True))
    s.handle({"type": "update_settings", "word_align": True})
    wait_for(lambda: align_events(events) and align_events(events)[-1]["state"] == "error")
    assert "no weights" in align_events(events)[-1]["message"]
    assert getattr(audio, "word_aligner", None) is None and s.config()["defaults"]["word_align"] is False

def test_word_align_without_an_aligner_or_with_a_bad_value_is_rejected(session, events):
    session.handle({"type": "update_settings", "word_align": "yes"})
    assert events[-1]["code"] == "bad_settings"
    session.handle({"type": "update_settings", "word_align": True})
    assert align_events(events)[-1]["state"] == "error"                # this server has no aligner

def test_turn_log_records_word_align(make, events, sink, audio):
    fa = FakeAligner(); s = make(word_aligner=fa)
    s.handle({"type": "update_settings", "word_align": True})
    wait_for(lambda: audio.__dict__.get("word_aligner") is fa)
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: sink)
    assert sink[-1]["word_align"] is True


def test_barge_settings_validated(session, events):
    session.handle({"type": "update_settings", "barge_in_mode": "loud"})
    session.handle({"type": "update_settings", "barge_in_min_ms": 1001})
    session.handle({"type": "update_settings", "barge_in_min_ms": True})
    session.handle({"type": "update_settings", "barge_in_mode": "words"})      # no realtime model
    assert [e["code"] for e in events if e["type"] == "error"] == ["bad_settings"] * 4
    session.handle({"type": "update_settings", "barge_in_mode": "onset", "barge_in_min_ms": 0})
    d = session.config()["defaults"]
    assert d["barge_in_mode"] == "onset" and d["barge_in_min_ms"] == 0
    assert session.config()["barge_words_available"] is False


def test_barge_defaults_off(session):
    d = session.config()["defaults"]
    assert d["barge_in_mode"] == "off" and d["barge_in_min_ms"] == 200


def test_words_mode_falls_back_when_realtime_unloaded(session_with_models, events):
    s = session_with_models
    s.handle({"type": "select_model", "role": "stt_realtime", "slug": "nemotron-rt"})
    wait_for(lambda: any(e["type"] == "config" for e in events) and not s._switching.locked())
    assert s.barge_words_available()
    s.handle({"type": "update_settings", "barge_in_mode": "words"}); assert s.barge_in_mode == "words"
    events.clear()
    s.handle({"type": "select_model", "role": "stt_realtime", "slug": "off"})
    cfg = wait_for(lambda: next((e for e in events if e["type"] == "config"), None))
    assert cfg["defaults"]["barge_in_mode"] == "onset" and cfg["barge_words_available"] is False


# ---------- barge-in: arming, triggers and fire (Task 4) ----------

class FakeModels:
    """Just enough of ModelManager for a session whose realtime STT is loaded (words mode)."""
    current = {"stt_final": "whisper-small-en", "stt_realtime": "nemotron-rt", "tts": "kokoro"}
    def runtime(self): return "in-process"


def armed(make, mode, min_ms=30):
    """A session in barge-in `mode` with the mic on, inside typed turn 1 ("Hi") that is gated after its
    first chunk, so the turn is running and armed when this returns."""
    s = make(models=FakeModels()) if mode == "words" else make()
    s.handle({"type": "update_settings", "barge_in_mode": mode, "barge_in_min_ms": min_ms})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.backend.gate = threading.Event()
    events = s._emit_fn.__self__          # the make fixture attaches events.append
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    return s


def test_mute_kept_when_off_and_skipped_when_armed(gated_session, audio, events):
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.backend.gate.set(); wait_for(lambda: "mute:False" in audio.log)
    assert audio.log == ["mute:True", "play", "mute:False"]
    audio.log.clear(); events.clear(); gated_session.backend.gate.clear()
    gated_session.handle({"type": "update_settings", "barge_in_mode": "onset"})
    gated_session.handle({"type": "start_listening"}); wait_for(lambda: audio.recorder.waiting)
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.backend.gate.set(); wait_for(lambda: "assistant_done" in types(events))
    assert not any(x.startswith("mute:") for x in audio.log)

def test_onset_fires_after_min_ms(make, backend, events, stream):
    s = armed(make, "onset", 30); s.on_recording_start()
    ev = wait_for(lambda: next((e for e in events if e["type"] == "barge_in"), None))
    assert ev["turn_id"] == 1 and wait_for(lambda: stream.stopped)
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert done["interrupted"] is True

def test_onset_cancelled_by_pause_counts_false_trigger(make, backend, sink, events):
    s = armed(make, "onset", 200); s.on_recording_start(); s.on_speech_pause(); time.sleep(0.3)
    assert "barge_in" not in types(events)
    backend.gate.set(); wait_for(lambda: sink)
    assert sink[0]["barge_false_triggers"] == 1 and sink[0]["barge_in_mode"] == "onset"
    assert sink[0]["barge_in_min_ms"] == 200

def test_onset_rearms_when_speech_resumes(make, events):               # Review Focus 1
    s = armed(make, "onset", 50); s.on_recording_start(); s.on_speech_pause(); s.on_speech_resume()
    wait_for(lambda: "barge_in" in types(events))

def test_resume_after_recording_stop_does_not_arm(make, events):       # Review Focus 5
    s = armed(make, "onset", 30); s.on_recording_start(); s.on_speech_pause(); s.on_recording_stop()
    s.on_speech_resume(); time.sleep(0.15)
    assert "barge_in" not in types(events)

def test_words_fires_on_real_partial_only(make, events):
    s = armed(make, "words"); s.on_recording_start(); s.on_partial("you"); time.sleep(0.05)
    assert "barge_in" not in types(events)
    s.on_partial("wait a second"); wait_for(lambda: "barge_in" in types(events))
    assert "user_partial" not in types(events)            # partials are still dropped during a turn

def test_words_recording_stop_without_partial_is_false_trigger(make, backend, sink, events):
    s = armed(make, "words"); s.on_recording_start(); s.on_partial("you."); s.on_recording_stop()   # "um" is not noise to is_noise
    time.sleep(0.05); assert "barge_in" not in types(events)
    backend.gate.set(); wait_for(lambda: sink)
    assert sink[0]["barge_false_triggers"] == 1 and sink[0]["barge_in_mode"] == "words"

def test_fires_once_and_spans_recorded(make, events, sink):
    s = armed(make, "onset", 0); s.on_recording_start(); s.on_recording_start()
    wait_for(lambda: sink); time.sleep(0.05)
    assert types(events).count("barge_in") == 1
    d = sink[0]["spans"]["barge_detect_ms"]
    assert isinstance(d, int) and d >= 0 and sink[0]["interrupted"] is True

def test_not_armed_when_off_or_mic_off(make, backend, events):
    s = armed(make, "off"); s.on_recording_start(); time.sleep(0.1)
    assert "barge_in" not in types(events)
    backend.gate.set(); wait_for(lambda: "assistant_done" in types(events))
    s.handle({"type": "stop_listening"}); wait_for(lambda: not s.audio.recorder.waiting)
    s.handle({"type": "update_settings", "barge_in_mode": "onset", "barge_in_min_ms": 0})
    events.clear(); backend.gate.clear()
    s.handle({"type": "send_text", "text": "Again"}); wait_for(lambda: "assistant_delta" in types(events))
    s.on_recording_start(); time.sleep(0.1)
    assert "barge_in" not in types(events)

def test_disarmed_after_turn_end(make, backend, events):
    s = armed(make, "onset", 0); backend.gate.set(); wait_for(lambda: "metrics" in types(events))
    wait_for(lambda: s._current_turn is None)
    s.on_recording_start(); time.sleep(0.1)
    assert "barge_in" not in types(events)

def test_barge_utterance_timing_goes_to_next_turn(make, timer, events):  # Review Focus 2
    s = armed(make, "onset", 0); timer.mark("speech_end")                # recorder marks during the turn
    s.on_recording_start()
    wait_for(lambda: "metrics" in types(events))
    m = next(e for e in events if e["type"] == "metrics")
    assert m["source"] == "text" and m["marks"]["speech_end"] is None    # not the typed turn's origin
    wait_for(lambda: timer.has("speech_end"))                            # kept for the next turn

@pytest.mark.parametrize("cmd", ["stop_listening", "clear"])
def test_mic_off_and_clear_disarm(make, events, cmd):
    s = armed(make, "onset", 100); s.on_recording_start()
    s.handle({"type": cmd}); time.sleep(0.2)
    assert "barge_in" not in types(events)


# ---------- barge-in follow-ups from the Task 4 review ----------

def test_mic_off_clears_recording(make, events, backend):
    # RealtimeSTT may not fire on_recording_stop on abort(): a stale _recording must not let a later
    # on_speech_resume (or arming) start a phantom onset.
    s = make(); s.handle({"type": "update_settings", "barge_in_mode": "onset", "barge_in_min_ms": 0})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.on_recording_start()                                   # idle: not armed, but recording
    s.handle({"type": "stop_listening"}); wait_for(lambda: not s.audio.recorder.waiting)
    assert s._recording is False
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    backend.gate = threading.Event()
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    s.on_speech_resume(); time.sleep(0.1)
    assert "barge_in" not in types(events)

def test_stt_switch_clears_recording(session_with_models, recorder, backend, events):   # fix round 1
    # The switch aborts and replaces the recorder; the old recording's on_recording_stop never comes.
    s = session_with_models
    s.handle({"type": "update_settings", "barge_in_mode": "onset", "barge_in_min_ms": 30})
    s.handle({"type": "start_listening"}); wait_for(lambda: recorder.waiting)
    s.on_recording_start()                                   # idle: not armed, but recording
    s.handle({"type": "select_model", "role": "stt_realtime", "slug": "nemotron-rt"})
    wait_for(lambda: any(e["type"] == "model_status" and e["state"] == "ready" for e in events))
    wait_for(lambda: not s._switching.locked() and s.audio.recorder.waiting)
    backend.gate = threading.Event()
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    time.sleep(0.15)
    assert "barge_in" not in types(events)

def test_close_clears_recording(session):
    session.on_recording_start(); session.close()
    assert session._recording is False

def test_hold_before_turn_is_armed(make, timer):
    # The hold must be active before a recorder callback can see the turn armed and mark.
    seen = []
    real_hold = timer.hold
    s = make()
    timer.hold = lambda: (seen.append(s._barge_turn), real_hold())[1]
    s.handle({"type": "update_settings", "barge_in_mode": "onset"})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: seen)
    assert seen == [None]

def test_onset_recording_stop_cancels_pending_timer(make, backend, sink, events):
    s = armed(make, "onset", 200); s.on_recording_start(); s.on_recording_stop(); time.sleep(0.3)
    assert "barge_in" not in types(events)
    backend.gate.set(); wait_for(lambda: sink)
    assert sink[0]["barge_false_triggers"] == 1 and sink[0]["marks"]["barge_onset"] is None

def test_onset_pause_then_stop_counts_once(make, backend, sink, events):
    s = armed(make, "onset", 200); s.on_recording_start(); s.on_speech_pause(); s.on_recording_stop()
    backend.gate.set(); wait_for(lambda: sink)
    assert sink[0]["barge_false_triggers"] == 1

def test_onset_arms_mid_utterance(make, backend, events):
    s = make(); s.handle({"type": "update_settings", "barge_in_mode": "onset", "barge_in_min_ms": 30})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.on_recording_start()                                   # the user is already speaking
    backend.gate = threading.Event()
    s.handle({"type": "send_text", "text": "Hi"})
    ev = wait_for(lambda: next((e for e in events if e["type"] == "barge_in"), None))
    assert ev["turn_id"] == 1


# ---------- barge-in: history cut from playback_cut (Task 5) ----------

def test_barge_cut_stores_heard_text(make, conv, events):
    s = armed(make, "onset", 0); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events))
    s.handle({"type": "playback_cut", "turn_id": 1, "heard": "Hello"})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert done["heard"] == "Hello" and done["text"] == "Hello" and conv.turns == [("Hi", "Hello")]

def test_cut_ack_before_wait_is_kept(gated_session, conv, events, audio, timer):     # Review Focus 3
    audio.play_seconds = 5.0
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "playback_cut", "turn_id": 1, "heard": "Hel"})   # before stop
    assert timer.has("playback_cut")
    gated_session.handle({"type": "stop_speaking"})
    wait_for(lambda: conv.turns)
    assert conv.turns == [("Hi", "Hel")]

def test_empty_heard_stores_no_exchange(gated_session, conv, events, sink):
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "stop_speaking"})
    gated_session.handle({"type": "playback_cut", "turn_id": 1, "heard": ""})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert done["heard"] == "" and done["interrupted"] is True and conv.turns == []
    wait_for(lambda: sink); assert sink[0]["heard"] == ""

def test_no_ack_keeps_full_reply(gated_session, conv, events, sink):
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "stop_speaking"})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert conv.turns[0][1] == done["text"] != "" and done["heard"] is None
    wait_for(lambda: sink); assert sink[0]["heard"] is None

@pytest.mark.parametrize("cut", [{"turn_id": 99, "heard": "x"}, {"turn_id": 1, "heard": 5}, {"turn_id": 1},
                                 {"turn_id": "1", "heard": "x"}, {"turn_id": True, "heard": "x"}])
def test_stale_cut_ignored(gated_session, conv, events, cut):
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "playback_cut", **cut})
    gated_session.handle({"type": "stop_speaking"})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert "error" not in types(events) and conv.turns == [("Hi", done["text"])] and done["text"] != ""
    assert done["heard"] is None

def test_stop_button_uses_heard_text(gated_session, conv, events):            # Review Focus 4 (mode off)
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "stop_speaking"})
    gated_session.handle({"type": "playback_cut", "turn_id": 1, "heard": "Hel"})
    wait_for(lambda: conv.turns)
    assert conv.turns == [("Hi", "Hel")]

def test_cut_when_idle_is_ignored(session, events):
    session.handle({"type": "playback_cut", "turn_id": 1, "heard": "x"}); assert events == []

def test_uninterrupted_turn_does_not_wait(session, events, conv):
    session.ack_timeout = 1.0
    t0 = time.monotonic(); session.handle({"type": "send_text", "text": "Hi"})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert time.monotonic() - t0 < 0.5 and done["heard"] is None and conv.turns == [("Hi", "Hello there.")]

def test_server_mode_does_not_wait_for_cut(gated_session, audio, conv, events):
    audio.output_format = None
    gated_session.ack_timeout = 1.0
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    t0 = time.monotonic(); gated_session.handle({"type": "stop_speaking"})
    done = wait_for(lambda: next((e for e in events if e["type"] == "assistant_done"), None))
    assert time.monotonic() - t0 < 0.5 and done["heard"] is None and conv.turns[0][1] == done["text"]


# ---------- final review fixes ----------

def test_noise_after_barge_logs_false_fire(make, recorder, sink, events):
    # RealtimeSTT's pause callback comes too late to cancel a short onset timer, so a cough fires the
    # barge-in; the next transcript (noise) counts it after the fact.
    s = armed(make, "onset", 30); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events))
    wait_for(lambda: any("event" not in r for r in sink))                 # the barged turn's own record
    recorder.texts.append("you")
    ev = wait_for(lambda: next((r for r in sink if r.get("event") == "barge_false_fire"), None))
    assert ev["turn_id"] == 1 and ev["barge_in_mode"] == "onset" and ev["barge_in_min_ms"] == 30
    assert ev["llm_backend"] == "llamacpp" and "ts" in ev
    recorder.texts.append("."); time.sleep(0.15)
    assert sum(r.get("event") == "barge_false_fire" for r in sink) == 1   # counted once

def test_real_words_after_barge_log_no_false_fire(make, backend, recorder, sink, events):
    s = armed(make, "onset", 30); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events))
    wait_for(lambda: any("event" not in r for r in sink))
    s.on_recording_stop(); backend.gate.set()                             # the barge utterance ends
    recorder.texts.append("Wait a second")
    wait_for(lambda: sum("event" not in r for r in sink) == 2)            # the barge utterance's own turn
    recorder.texts.append("you"); time.sleep(0.15)
    assert not any(r.get("event") == "barge_false_fire" for r in sink)

@pytest.mark.parametrize("cmd", ["stop_listening", "clear"])
def test_mic_off_and_clear_drop_pending_false_fire(make, sink, events, cmd):
    s = armed(make, "onset", 0); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events))
    assert s._barge_pending is not None
    s.handle({"type": cmd}); assert s._barge_pending is None

def test_noise_during_armed_typed_turn_keeps_its_marks(make, backend, recorder, sink):
    s = armed(make, "onset", 1000)
    recorder.texts.append("you"); wait_for(lambda: not recorder.texts); time.sleep(0.1)
    backend.gate.set(); r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["marks"]["input"] == 0 and r["spans"]["llm_ttft_ms"] is not None

def test_barge_cuts_before_it_tells_the_browser(make, audio, events):
    s = armed(make, "onset", 0)
    audio.cut = lambda: events.append({"type": "_cut"})
    s.on_recording_start(); wait_for(lambda: "barge_in" in types(events))
    assert types(events).index("_cut") < types(events).index("barge_in")

def test_stop_disarms_barge_in(make, events):
    s = armed(make, "onset", 30)
    s.handle({"type": "stop_speaking"}); s.on_recording_start(); time.sleep(0.15)
    assert "barge_in" not in types(events)

def test_stop_cancels_pending_onset(make, events, sink, timer):
    s = armed(make, "onset", 200); s.on_recording_start()
    s.handle({"type": "stop_speaking"}); time.sleep(0.3)
    assert "barge_in" not in types(events)
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["marks"]["barge_onset"] is None and r["barge_false_triggers"] == 0

def test_words_mode_arms_mid_utterance_with_onset(make, backend, sink, events, timer):
    s = make(models=FakeModels())
    s.handle({"type": "update_settings", "barge_in_mode": "words"})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.on_recording_start()                                   # the user is already speaking
    backend.gate = threading.Event()
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    assert timer.has("barge_onset")
    s.on_recording_stop()                                    # ended without a real word
    backend.gate.set(); r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["barge_false_triggers"] == 1


# ---------- v4: speaker diarization lifecycle (plan Task 6) ----------

class FakeDiarizer:
    """Scripted timeline. share() pops from shares (None: not covered yet) and then repeats the last value.
    Like the real Diarizer, start() is a no-op while the previous run is still alive (not stopped), and
    fire() reports at most once per start()."""
    def __init__(self, ready=True, fail_load=None):
        self.ready, self.fail_load, self.mode = ready, fail_load, "ultra_low_latency"
        self.pos = self.cov = 0; self.speaker = 0; self.shares = [1.0]; self.windows = []
        self.loads = self.resets = 0; self.started = False; self.on_error = None; self.load_gate = None
        self.stops = 0; self.stop_delay = 0; self.reported = False
    def load(self):
        self.loads += 1
        if self.load_gate: self.load_gate.wait(2)
        if self.fail_load: raise RuntimeError(self.fail_load)
        self.ready = True
    def set_mode(self, m): self.mode = m; self.reset()
    def start(self):
        if self.started: return          # old thread still alive: the real start() returns early
        self.started, self.reported = True, False
    def stop(self):
        self.stops += 1; time.sleep(self.stop_delay); self.started = False
    def fire(self, reason, message):     # Diarizer._report: once per start()
        if self.reported: return
        self.reported = True; self.on_error(reason, message)
    def feed(self, pcm): pass
    def position(self): return self.pos
    def covered(self): return self.cov
    def speaker_between(self, s, e): self.windows.append((s, e)); return self.speaker
    def share(self, spk, s, e):
        self.windows.append((s, e)); return self.shares.pop(0) if len(self.shares) > 1 else self.shares[0]
    def reset(self): self.resets += 1
    def rtf(self): return 0.1

@pytest.fixture
def diar(): return FakeDiarizer()

def diar_session(make, fd, **extra):
    def factory(on_error): fd.on_error = on_error; return fd
    return make(diarizer_factory=factory, **extra)

def diar_events(events): return [e for e in events if e["type"] == "diarization"]

def turn_on(s, events):
    s.handle({"type": "update_settings", "diarization": True})
    wait_for(lambda: diar_events(events) and diar_events(events)[-1]["state"] == "ready")

def test_diar_settings_validated_and_reported(make, diar, events):
    s = diar_session(make, diar)
    for bad in ({"diarization": "yes"}, {"diar_mode": "fast"}, {"diar_wait_ms": 2001}, {"diar_wait_ms": True}):
        s.handle({"type": "update_settings", **bad})
    assert [e["code"] for e in events if e["type"] == "error"] == ["bad_settings"] * 4
    s.handle({"type": "update_settings", "diar_mode": "low_latency", "diar_wait_ms": 0})
    c = s.config(); d = c["defaults"]
    assert d["diarization"] is False and d["diar_mode"] == "low_latency" and d["diar_wait_ms"] == 0
    assert c["diarization_available"] is True

def test_diar_defaults_and_unavailable_without_factory(session, events):
    c = session.config()
    assert c["defaults"]["diarization"] is False and c["defaults"]["diar_mode"] == "ultra_low_latency"
    assert c["defaults"]["diar_wait_ms"] == 600 and c["diarization_available"] is False
    session.handle({"type": "update_settings", "diarization": True})
    assert diar_events(events)[-1]["state"] == "error" and session.diarization is False

def test_diar_on_off_attaches_logs_and_writes_events(make, diar, events, audio, sink, caplog):
    diar.ready = False; s = diar_session(make, diar)
    with caplog.at_level(logging.INFO, logger="voicebot.session"):
        turn_on(s, events)
        assert [e["state"] for e in diar_events(events)] == ["loading", "ready"]
        assert audio.diarizer is diar and diar.started and s.config()["defaults"]["diarization"] is True
        s.handle({"type": "update_settings", "diarization": False})
    assert audio.diarizer is None and not diar.started and diar_events(events)[-1]["state"] == "off"
    on, off = [r for r in sink if "event" in r]
    assert on["event"] == "diarizer_on" and on["diar_mode"] == "ultra_low_latency" and isinstance(on["load_ms"], int)
    assert off["event"] == "diarizer_off" and off["reason"] == "user" and "ts" in off
    assert "diarizer on: mode=ultra_low_latency" in caplog.text and "diarizer off: user" in caplog.text

def test_off_while_loading_stays_off(make, diar, events, audio, sink):          # Review Focus 3
    diar.ready = False; diar.load_gate = threading.Event(); s = diar_session(make, diar)
    s.handle({"type": "update_settings", "diarization": True})
    s.handle({"type": "update_settings", "diarization": False}); diar.load_gate.set()
    wait_for(lambda: diar.loads == 1 and not s._diar_loading)
    assert getattr(audio, "diarizer", None) is None and s.diarization is False
    assert not any(r.get("event") == "diarizer_on" for r in sink)

def test_load_failure_reports_error(make, events, sink):
    fd = FakeDiarizer(ready=False, fail_load="no cuda"); s = diar_session(make, fd)
    s.handle({"type": "update_settings", "diarization": True})
    wait_for(lambda: diar_events(events)[-1]["state"] == "error")
    assert "no cuda" in diar_events(events)[-1]["message"] and s.diarization is False
    assert sink[-1]["event"] == "diarizer_off" and sink[-1]["reason"] == "error"

def test_diarizer_error_switches_off(make, diar, events, audio, sink):
    s = diar_session(make, diar); turn_on(s, events)
    diar.on_error("overflow", "50 frames dropped")
    assert s.diarization is False and audio.diarizer is None
    assert diar_events(events)[-1] == {"type": "diarization", "state": "error", "message": "50 frames dropped"}
    assert sink[-1]["event"] == "diarizer_off" and sink[-1]["reason"] == "overflow"

def test_clear_switch_and_mode_change_reset(make, diar, events):
    s = diar_session(make, diar); turn_on(s, events); base = diar.resets
    s.handle({"type": "clear"}); assert diar.resets == base + 1
    s.handle({"type": "update_settings", "diar_mode": "low_latency"})
    assert diar.mode == "low_latency" and diar.resets == base + 2

def test_model_switch_resets_the_diarizer(session_with_models, diar, events):
    s = session_with_models
    def factory(on_error): diar.on_error = on_error; return diar
    s.diarizer_factory = factory
    turn_on(s, events); base = diar.resets
    s.handle({"type": "select_model", "role": "tts", "slug": "kokoro"})
    wait_for(lambda: not s._switching.locked() and diar.resets > base)

def test_reenable_after_overflow_reports_errors_again(make, diar, events, audio, sink):   # fix round 1
    s = diar_session(make, diar); turn_on(s, events)
    diar.stop_delay = 0.1                    # the stop spawned by the error is still running when "on" comes
    diar.fire("overflow", "50 frames dropped")
    turn_on(s, events)
    time.sleep(0.2)                          # a late stop must not end the new run
    assert s.diarization is True and audio.diarizer is diar and diar.started
    diar.fire("overflow", "50 frames dropped")
    assert [e["state"] for e in diar_events(events)].count("error") == 2 and s.diarization is False
    assert [r["reason"] for r in sink if r.get("event") == "diarizer_off"] == ["overflow", "overflow"]


# ---------- v4 Task 7: turn check ----------

def voice_turn(s, recorder, events, text="Hello there"):
    s.on_recording_start(); s.on_recording_stop(); recorder.texts.append(text)
    return wait_for(lambda: next((e for e in events if e["type"] == "user_transcript"), None))

def listening_diar_session(make, diar, events):
    s = diar_session(make, diar); turn_on(s, events)
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    return s

def test_speaker_zero_is_answered_and_tagged(make, diar, events, recorder, sink, conv):
    diar.pos, diar.cov = 16000, 16000
    s = listening_diar_session(make, diar, events); ev = voice_turn(s, recorder, events)
    assert ev["speaker"] == 0 and ev["turn_id"] == 1 and "ignored" not in ev
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["diarization"] is True and r["diar_speaker"] == 0 and r["diar_mode"] == "ultra_low_latency"
    assert isinstance(r["spans"]["diar_wait_ms"], int) and r["diar_rtf"] == 0.1 and r["diar_lag_ms"] == 0
    assert diar.windows[0] == (16000 - 3200, 16000)                    # 0.2 s pre-roll at 16 kHz

def test_other_speaker_is_ignored_and_logged(make, diar, events, recorder, sink, conv, backend):
    diar.pos = diar.cov = 16000; diar.speaker = 1
    s = listening_diar_session(make, diar, events); ev = voice_turn(s, recorder, events, "Not you")
    assert ev == {"type": "user_transcript", "text": "Not you", "turn_id": None, "speaker": 1, "ignored": True}
    rec = wait_for(lambda: next((x for x in sink if x.get("event") == "diar_ignored"), None))
    assert rec["speaker"] == 1 and rec["text"] == "Not you" and isinstance(rec["diar_wait_ms"], int)
    time.sleep(0.05); assert backend.calls == [] and conv.messages("x")[1:-1] == []

def test_unknown_passes(make, diar, events, recorder, backend):
    diar.pos = diar.cov = 16000; diar.speaker = None
    s = listening_diar_session(make, diar, events); assert voice_turn(s, recorder, events)["speaker"] == "unknown"
    wait_for(lambda: backend.calls)

def test_timeout_passes_as_unknown(make, diar, events, recorder, sink):
    diar.pos, diar.cov = 16000, 0                                     # the timeline never catches up
    s = listening_diar_session(make, diar, events)
    s.handle({"type": "update_settings", "diar_wait_ms": 100})
    assert voice_turn(s, recorder, events)["speaker"] == "unknown"
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert 90 <= r["spans"]["diar_wait_ms"] <= 400 and r["diar_lag_ms"] == 1000

def test_diarizer_failure_during_wait_passes_at_once(make, diar, events, recorder):   # Review Focus 1
    diar.pos, diar.cov = 16000, 0
    s = listening_diar_session(make, diar, events); s.handle({"type": "update_settings", "diar_wait_ms": 2000})
    s.on_recording_start(); s.on_recording_stop(); recorder.texts.append("Hello there")
    time.sleep(0.1); t0 = time.monotonic(); diar.on_error("error", "boom")
    ev = wait_for(lambda: next((e for e in events if e["type"] == "user_transcript"), None))
    assert ev["speaker"] == "unknown" and time.monotonic() - t0 < 0.5

def test_reset_mid_utterance_gives_unknown(make, diar, events, recorder):            # Review Focus 2
    diar.pos = diar.cov = 16000
    s = listening_diar_session(make, diar, events); s.on_recording_start()
    diar.pos = diar.cov = 800; s.handle({"type": "clear"})                # clock restarted below the start
    s.on_recording_stop(); recorder.texts.append("Hello there")
    assert wait_for(lambda: next((e for e in events if e["type"] == "user_transcript"), None))["speaker"] == "unknown"

def test_typed_turn_records_diarization_without_speaker(make, diar, events, sink):     # Review Focus 5
    s = diar_session(make, diar); turn_on(s, events)
    s.handle({"type": "send_text", "text": "Hi"})
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["diarization"] is True and r["diar_speaker"] is None and r["spans"]["diar_wait_ms"] is None
    assert "speaker" not in next(e for e in events if e["type"] == "user_transcript")

def test_diarization_off_records_and_events_like_v3(session, events, sink):
    session.handle({"type": "send_text", "text": "Hi"}); r = wait_for(lambda: sink and sink[-1])
    assert r["diarization"] is False and r["diar_mode"] is None and r["diar_speaker"] is None
    assert r["diar_rtf"] is None and r["diar_rejects"] == 0
    assert "speaker" not in next(e for e in events if e["type"] == "user_transcript")

def first_transcript(events):
    return wait_for(lambda: next((e for e in events if e["type"] == "user_transcript"), None))

def test_clear_mid_utterance_then_more_speech_gives_unknown(make, diar, events, recorder, backend):   # fix 1a
    diar.pos = diar.cov = 16000; diar.speaker = 1
    s = listening_diar_session(make, diar, events); s.on_recording_start()          # start 12800 (old clock)
    s.handle({"type": "clear"}); diar.pos = diar.cov = 16000                       # 1 s more on the new clock
    s.on_recording_stop(); recorder.texts.append("Hello there")
    assert first_transcript(events)["speaker"] == "unknown"; wait_for(lambda: backend.calls)

def test_clear_after_stop_gives_unknown_at_once(make, diar, events, recorder):                         # fix 1b
    diar.pos = diar.cov = 16000; diar.speaker = 1
    s = listening_diar_session(make, diar, events); s.handle({"type": "update_settings", "diar_wait_ms": 2000})
    s.on_recording_start(); s.on_recording_stop()
    s.handle({"type": "clear"}); diar.pos = diar.cov = 0                           # reset while STT runs
    t0 = time.monotonic(); recorder.texts.append("Hello there")
    assert first_transcript(events)["speaker"] == "unknown" and time.monotonic() - t0 < 0.5

def test_clear_during_wait_gives_unknown_at_once(make, diar, events, recorder):                        # fix 1b
    diar.pos, diar.cov = 16000, 0; diar.speaker = 1
    s = listening_diar_session(make, diar, events); s.handle({"type": "update_settings", "diar_wait_ms": 2000})
    s.on_recording_start(); s.on_recording_stop(); recorder.texts.append("Hello there")
    time.sleep(0.1); t0 = time.monotonic(); s.handle({"type": "clear"}); diar.cov = 16000
    assert first_transcript(events)["speaker"] == "unknown" and time.monotonic() - t0 < 0.5

def test_next_utterance_start_keeps_the_previous_window(make, diar, events, recorder, sink):            # fix 2
    diar.pos = diar.cov = 16000; diar.speaker = 1
    s = listening_diar_session(make, diar, events)
    s.on_recording_start(); s.on_recording_stop(); diar.pos = 17600; s.on_recording_start()
    recorder.texts.append("Not you")
    assert first_transcript(events) == {"type": "user_transcript", "text": "Not you", "turn_id": None,
                                        "speaker": 1, "ignored": True}
    assert diar.windows[0] == (12800, 16000)


# ---------- v4 Task 8: barge-in check ----------

def armed_diar(make, diar, events, mode, min_ms=0, wait_ms=600):
    def factory(on_error): diar.on_error = on_error; return diar
    extra = {"diarizer_factory": factory}
    s = make(models=FakeModels(), **extra) if mode == "words" else make(**extra)
    turn_on(s, events); s.handle({"type": "update_settings", "diar_wait_ms": wait_ms})
    s.handle({"type": "update_settings", "barge_in_mode": mode, "barge_in_min_ms": min_ms})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.backend.gate = threading.Event()
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    return s

def test_barge_speaker_zero_fires(make, diar, events, sink):
    diar.pos = 32000; diar.shares = [0.9]
    s = armed_diar(make, diar, events, "onset"); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events))
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["diar_rejects"] == 0 and r["interrupted"] is True
    assert diar.windows[-1] == (32000 - 3200, 32000)

def test_barge_other_speaker_rejected_and_counted(make, diar, events, sink, backend):
    diar.pos = 32000; diar.shares = [0.2]
    s = armed_diar(make, diar, events, "onset"); s.on_recording_start(); time.sleep(0.2)
    assert "barge_in" not in types(events)
    backend.gate.set(); r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["diar_rejects"] == 1 and r["interrupted"] is False

def test_barge_waits_for_a_lagging_diarizer(make, diar, events, sink):
    diar.pos = 32000; diar.shares = [None, None, None, 0.8]
    s = armed_diar(make, diar, events, "onset"); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events))
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["spans"]["barge_detect_ms"] >= 100                           # three 40 ms polls before the decision

def test_barge_fails_open_when_the_diarizer_never_catches_up(make, diar, events):
    diar.pos = 32000; diar.shares = [None]
    s = armed_diar(make, diar, events, "onset", wait_ms=150); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events), timeout=1.0)

def test_barge_rejected_onset_rearms_on_resume(make, diar, events):
    diar.pos = 32000; diar.shares = [0.1, 0.9]
    s = armed_diar(make, diar, events, "onset"); s.on_recording_start(); time.sleep(0.15)
    assert "barge_in" not in types(events)
    s.on_speech_pause(); s.on_speech_resume(); wait_for(lambda: "barge_in" in types(events))
    assert diar.windows[0] == (32000 - 3200, 32000)                       # the recording's onset, pre-roll included
    assert diar.windows[-1] == (32000 - 3200, 32000)                      # the resume onset too: never an empty window

def test_words_mode_reject_holds_until_next_recording(make, diar, events):
    diar.pos = 32000; diar.shares = [0.1, 0.9]
    s = armed_diar(make, diar, events, "words"); s.on_recording_start(); s.on_partial("hello there")
    time.sleep(0.15); s.on_partial("hello there again"); time.sleep(0.1)
    assert "barge_in" not in types(events)
    s.on_recording_stop(); s.on_recording_start(); s.on_partial("stop please")
    wait_for(lambda: "barge_in" in types(events))

def test_barge_without_diarization_is_v3(make, events):
    s = armed(make, "onset", 0); s.on_recording_start()
    assert "barge_in" in types(events)                                   # same thread, no check thread

def test_new_recording_during_a_reject_check_is_checked_after_it(make, diar, events, sink):   # fix round 1
    diar.pos = 32000; diar.shares = [None, None, 0.1, 0.9]                # the first check rejects after ~80 ms
    s = armed_diar(make, diar, events, "onset"); s.on_recording_start(); time.sleep(0.01)
    s.on_recording_stop(); s.on_recording_start()                         # a new onset while it still runs
    wait_for(lambda: "barge_in" in types(events))
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["diar_rejects"] == 1 and r["interrupted"] is True


# ---------- v4 final review fixes ----------

def test_barge_fires_at_once_on_a_covered_window_with_no_speaker(make, diar, events, sink):   # final 1
    diar.pos = diar.cov = 32000; diar.shares = [None]                     # covered, but no voiced frame
    s = armed_diar(make, diar, events, "onset", wait_ms=2000); t0 = time.monotonic(); s.on_recording_start()
    wait_for(lambda: "barge_in" in types(events), timeout=0.5)
    assert time.monotonic() - t0 < 0.3
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["spans"]["barge_detect_ms"] < 300

def test_mic_off_during_the_decision_drops_the_transcript(make, diar, events, recorder, backend):   # final 2
    diar.pos, diar.cov = 16000, 0                                          # the decision waits
    s = listening_diar_session(make, diar, events); s.handle({"type": "update_settings", "diar_wait_ms": 2000})
    s.on_recording_start(); s.on_recording_stop(); recorder.texts.append("Hello there")
    time.sleep(0.1); s.handle({"type": "stop_listening"}); diar.cov = 16000    # decided (Speaker 0) after Mic off
    time.sleep(0.2)
    assert "user_transcript" not in types(events) and backend.calls == []
    wait_for(lambda: [e for e in events if e["type"] == "status"][-1]["state"] == "idle")

def test_close_writes_diarizer_off(make, diar, events, sink):                                   # final 3
    s = diar_session(make, diar); turn_on(s, events)
    s.close()
    assert sink[-1]["event"] == "diarizer_off" and sink[-1]["reason"] == "close"
    s.close()                                                              # a second close writes nothing more
    assert [r.get("reason") for r in sink if r.get("event") == "diarizer_off"] == ["close"]

def test_words_stop_during_a_running_check_is_not_a_false_trigger(make, diar, events, sink, backend):  # final 4
    diar.pos = 32000; diar.shares = [None, None, None, 0.9]               # the check polls ~120 ms, then fires
    s = armed_diar(make, diar, events, "words"); s.on_recording_start(); s.on_partial("hello there")
    time.sleep(0.03); s.on_recording_stop()
    wait_for(lambda: "barge_in" in types(events))
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["barge_false_triggers"] == 0 and r["spans"]["barge_detect_ms"] is not None


# --- LLM switching (spec 2026-12-09 §6) ---
from voicebot.catalog import Entry as _Entry

_LLMS = [_Entry(slug="qwen3-5-9b", kind="llm", role=None, engine="llamacpp", model="q:Q4", device="cuda",
                family="qwen", vram_mb=7000, label="Base · Qwen"),
         _Entry(slug="gemma-4-e4b", kind="llm", role=None, engine="llamacpp", model="g:Q4", device="cuda",
                family="gemma", vram_mb=6500, label="Base · Gemma")]


class LlmBackend(FakeBackend):
    def __init__(self, switchable=True, fail=False):
        super().__init__(); self.switchable, self.fail, self.switched = switchable, fail, []
    def switch(self, entry):
        if self.fail: raise LLMError("gemma would not start")
        self.switched.append(entry.slug); self.model_label = entry.label


@pytest.fixture
def llm_backend(): return LlmBackend()


@pytest.fixture
def session_with_llm(llm_backend, audio, stream, conv, recorder, events, timer, sink):
    pool = by_slug(load_catalog(Path(__file__).parent / "fixtures" / "en_pool.toml"))
    entries = [pool[s] for s in ("whisper-small-en", "kokoro")] + _LLMS
    models = ModelManager(entries, Settings.load(env={"STT_FINAL": "whisper-small-en", "TTS_MODEL": "kokoro"}),
                          recorder_factory=lambda f, r, **kw: recorder, tts_factory=fake_tts_stream,
                          unload=lambda o: None, llm="qwen3-5-9b")
    models.start(False, {})
    audio.recorder = recorder
    s = VoiceSession(backend=llm_backend, audio=audio, stream=stream, conversation=conv,
                     params=GenerationParams(0.7, 0.8, 256), voice="af_heart", voices=["af_heart"],
                     info=dict(INFO), timer=timer, metrics_sink=sink.append, ack_timeout=0.05, models=models,
                     callbacks={})
    s.attach(events.append, lambda b: None)
    yield s
    if llm_backend.gate is not None: llm_backend.gate.set()
    s.close()


def test_config_reports_llm(session_with_llm):
    cfg = session_with_llm.config()
    assert (cfg["llm"], cfg["llm_switchable"], cfg["llm_vram_mb"]) == ("qwen3-5-9b", True, 7000)


def test_select_llm_switches_and_sends_config(session_with_llm, llm_backend, events):
    session_with_llm.handle({"type": "select_model", "role": "llm", "slug": "gemma-4-e4b"})
    st = wait_for(lambda: next((e for e in events if e["type"] == "model_status" and e["state"] != "loading"), None))
    assert st["state"] == "ready" and llm_backend.switched == ["gemma-4-e4b"]
    cfg = wait_for(lambda: next((e for e in events if e["type"] == "config"), None))
    assert (cfg["llm"], cfg["model_label"], cfg["llm_vram_mb"]) == ("gemma-4-e4b", "Base · Gemma", 6500)
    assert INFO["model_label"] == "fake-model"   # the shared info dict is not mutated


def test_failed_llm_switch_reports_and_keeps_current(session_with_llm, llm_backend, events):
    llm_backend.fail = True
    session_with_llm.handle({"type": "select_model", "role": "llm", "slug": "gemma-4-e4b"})
    st = wait_for(lambda: next((e for e in events if e["type"] == "model_status" and e["state"] != "loading"), None))
    assert st["state"] == "failed" and "would not start" in st["message"]
    assert session_with_llm.models.current["llm"] == "qwen3-5-9b"


def test_llm_not_switchable_is_refused(session_with_llm, llm_backend, events):
    llm_backend.switchable = False
    session_with_llm.handle({"type": "select_model", "role": "llm", "slug": "gemma-4-e4b"})
    assert events[-1]["type"] == "error" and "LLAMA_AUTOSTART" in events[-1]["message"]
    assert session_with_llm.config()["llm_switchable"] is False


def test_llm_switch_refused_during_turn(session_with_llm, llm_backend, events):   # Review Focus 3
    llm_backend.gate = threading.Event()
    session_with_llm.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "user_transcript" in types(events))
    session_with_llm.handle({"type": "select_model", "role": "llm", "slug": "gemma-4-e4b"})
    assert events[-1]["code"] == "busy" and llm_backend.switched == []


def test_llm_switch_while_listening_keeps_listening_status(session_with_llm, recorder, events):   # final review
    session_with_llm.handle({"type": "start_listening"}); wait_for(lambda: recorder.waiting)
    session_with_llm.handle({"type": "select_model", "role": "llm", "slug": "gemma-4-e4b"})
    wait_for(lambda: any(e["type"] == "model_status" and e["state"] == "ready" for e in events))
    time.sleep(0.05)
    assert [e["state"] for e in events if e["type"] == "status"][-1] == "listening"


# ---------- tool calls with the mock shop (spec 2026-12-10) ----------

from voicebot.shop.mock_shop import MockShop
from voicebot.shop.tools_v1 import SELLER_SYSTEM_PROMPT, TOOLS


class ToolBackend(FakeBackend):
    supports_tools = True
    def __init__(self, steps):
        super().__init__(); self.steps, self.last_tool_calls, self.tool_kw = list(steps), [], []
    def stream(self, messages, params, stop_event, *, tools=None, tool_choice=None):
        self.calls.append((messages, params)); self.tool_kw.append(tools)
        step = self.steps.pop(0) if self.steps else ["ok"]
        self.last_tool_calls = [s for s in step if isinstance(s, dict)]
        for s in step:
            if isinstance(s, str): yield s


def _idle(events):
    wait_for(lambda: types(events)[-1:] == ["status"] and events[-1]["state"] == "idle")


OFFERS = {"id": "c1", "name": "get_offers", "arguments": "{}"}


def test_tools_on_runs_the_calls_and_reports_them(make, events, conv, sink):
    s = make(shop=MockShop.load()); s.backend = b = ToolBackend([[OFFERS], ["অফার আছে।"]])
    s.handle({"type": "update_settings", "tools": True})
    s.handle({"type": "send_text", "text": "অফার আছে?"}); _idle(events)
    assert b.tool_kw == [TOOLS, TOOLS]
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["name"] == "get_offers" and call["result"]["offers"] and call["turn_id"] == 1
    assert next(e for e in events if e["type"] == "assistant_done")["text"] == "অফার আছে।"
    hist = conv.messages("next")
    assert [m["role"] for m in hist] == ["system", "user", "assistant", "tool", "assistant", "user"]
    rec = sink[-1]
    assert rec["tools_enabled"] is True and rec["tool_calls"][0]["name"] == "get_offers"


def test_tools_off_sends_no_tools(make, events):
    s = make(shop=MockShop.load()); s.backend = b = ToolBackend([["হ্যালো।"]])
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert b.tool_kw == [None] and not any(e["type"] == "tool_call" for e in events)


def test_tools_need_a_shop_and_a_tool_capable_llm(make, events):
    s = make()
    s.handle({"type": "update_settings", "tools": True})
    assert events[-1]["type"] == "error" and "shop" in events[-1]["message"]
    s2 = make(shop=MockShop.load())            # FakeBackend has no supports_tools
    s2.handle({"type": "update_settings", "tools": True})
    assert events[-1]["type"] == "error" and "tool" in events[-1]["message"]
    s2.handle({"type": "update_settings", "tools": "yes"})
    assert "true or false" in events[-1]["message"]


def test_tool_capable_backend_switched_away_answers_without_tools(make, events):
    s = make(shop=MockShop.load(), tools_enabled=True)
    s.backend = b = FakeBackend()             # e.g. a transformers LLM after a switch
    s.handle({"type": "send_text", "text": "হাই"}); _idle(events)
    assert b.calls and not any(e["type"] == "error" for e in events)


def test_config_reports_tools_and_the_seller_prompt(make):
    s = make(shop=MockShop.load(), tools_enabled=True)
    cfg = s.config()
    assert cfg["defaults"]["tools"] is True and cfg["tools_available"] is True
    assert cfg["seller_prompt"] == SELLER_SYSTEM_PROMPT and "{context}" in cfg["seller_rag_template"]
    assert make().config()["tools_available"] is False


def test_config_reports_the_sellora_prompt(make):
    from voicebot.shop.sellora import SELLORA_RAG_TEMPLATE, SELLORA_SYSTEM_PROMPT
    cfg = make().config()
    assert cfg["sellora_prompt"] == SELLORA_SYSTEM_PROMPT
    assert cfg["sellora_rag_template"] == SELLORA_RAG_TEMPLATE


def test_rag_stays_on_with_tools(make, events, rag):
    rag.result = Retrieval(chunks=[Hit("d1", "shop.txt", 0, "রঙধনু", 0.9)], context="[shop.txt, part 1]\nরঙধনু পোশাক ঘর")
    s = make(rag=rag, shop=MockShop.load(), tools_enabled=True); s.backend = b = ToolBackend([["জি।"]])
    s.handle({"type": "send_text", "text": "দোকানের নাম কী?"}); _idle(events)
    assert rag.queries == ["দোকানের নাম কী?"] and b.tool_kw == [TOOLS]
    assert "রঙধনু পোশাক ঘর" in b.calls[0][0][0]["content"]


def test_latin_words_are_respelled_for_the_tts_only(make, backend, stream, events, conv):
    from voicebot.bn.latin import Transliterator
    backend.chunks = ["Delivery char", "ge ৭০ টাকা।"]
    s = make(translit=Transliterator({"delivery": "ডেলিভারি", "charge": "চার্জ"}))
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_done" in types(events))
    assert stream.text() == "ডেলিভারি চার্জ ৭০ টাকা।"                       # what the TTS read
    done = next(e for e in events if e["type"] == "assistant_done")
    assert done["text"] == "Delivery charge ৭০ টাকা।"                         # what the chat shows
    assert "".join(e["text"] for e in events if e["type"] == "assistant_delta") == "Delivery charge ৭০ টাকা।"
    assert conv.turns == [("Hi", "Delivery charge ৭০ টাকা।")]


# ---------- start call greeting ----------

GREETING = "জি, আমি লিনা। বলুন, কীভাবে সাহায্য করতে পারি?"

def greeting_wav(tmp_path, seconds=0.5):
    import numpy as np, soundfile as sf
    p = tmp_path / "Lina(short).wav"; sf.write(p, np.zeros(int(24000 * seconds)), 24000); return p

def test_start_call_plays_the_reference_clip_as_the_greeting(session, stream, audio, events, conv, backend, tmp_path):
    stream.greeting = lambda: (GREETING, greeting_wav(tmp_path))
    conv.add_exchange("old", "old reply")
    session.handle({"type": "start_call"})
    wait_for(lambda: "assistant_done" in types(events) and events[-1].get("state") == "idle")
    assert [t for t in types(events) if t != "status"] == ["assistant_start", "assistant_segment", "assistant_words",
                                                           "assistant_done"]
    start, seg, words, done = [e for e in events if e["type"] != "status"]
    assert seg == {"type": "assistant_segment", "turn_id": start["turn_id"], "text": GREETING, "at_s": 0.0}
    assert words == {"type": "assistant_words", "turn_id": start["turn_id"], "word_s": None, "end_s": 0.5}
    assert done == {"type": "assistant_done", "text": GREETING, "interrupted": False, "heard": None}
    assert [e["state"] for e in events if e["type"] == "status"] == ["speaking", "idle"]
    assert len(audio.pcm) == 24000 and backend.calls == []        # the clip itself; no LLM, no synthesis
    # A new call starts fresh, and the LLM knows it already greeted.
    assert conv.messages("x") == [{"role": "system", "content": "SYS"}, {"role": "assistant", "content": GREETING},
                                  {"role": "user", "content": "x"}]

def test_start_call_without_a_clip_only_clears(session, audio, events, conv):
    conv.add_exchange("old", "old reply")
    session.handle({"type": "start_call"}); time.sleep(0.1)
    assert events == [] and conv.turns == [] and "pcm" not in audio.log

def test_start_call_with_server_speakers_has_no_greeting(session, stream, audio, events, tmp_path):
    stream.greeting = lambda: (GREETING, greeting_wav(tmp_path)); audio.output_format = None
    session.handle({"type": "start_call"}); time.sleep(0.1)
    assert events == [] and "pcm" not in audio.log

def test_start_call_while_a_reply_runs_is_busy(gated_session, stream, events, tmp_path):
    stream.greeting = lambda: (GREETING, greeting_wav(tmp_path))
    gated_session.handle({"type": "send_text", "text": "x"}); wait_for(lambda: "assistant_delta" in types(events))
    gated_session.handle({"type": "start_call"})
    assert events[-1]["type"] == "error" and events[-1]["code"] == "busy"

def test_stopped_greeting_keeps_only_what_was_heard(session, stream, events, conv, tmp_path):
    stream.greeting = lambda: (GREETING, greeting_wav(tmp_path, seconds=3))
    session.handle({"type": "start_call"}); wait_for(lambda: "speaking" in [e.get("state") for e in events])
    tid = next(e["turn_id"] for e in events if e["type"] == "assistant_start")
    session.handle({"type": "stop_speaking"})
    session.handle({"type": "playback_cut", "turn_id": tid, "heard": "জি, আমি লিনা।"})
    wait_for(lambda: "assistant_done" in types(events))
    done = next(e for e in events if e["type"] == "assistant_done")
    assert done["interrupted"] is True and done["heard"] == "জি, আমি লিনা।"
    assert conv.messages("x")[1] == {"role": "assistant", "content": "জি, আমি লিনা।"}

def test_unreadable_clip_reports_an_error_and_frees_the_turn(session, stream, events, tmp_path):
    bad = tmp_path / "bad.wav"; bad.write_bytes(b"RIFF")
    stream.greeting = lambda: (GREETING, bad)
    session.handle({"type": "start_call"}); wait_for(lambda: "error" in types(events))
    session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_done" in types(events))


def test_tts_summary_totals_the_turn_sentences():
    from voicebot.session import _tts_summary
    assert _tts_summary(None) is None and _tts_summary({"tts_sentences": []}) is None
    rec = {"tts_sentences": [{"synth_ms": 800, "audio_s": 2.104}, {"synth_ms": 1300, "audio_s": 2.4, "error": "x"}]}
    assert _tts_summary(rec) == {"synth_ms": 2100, "audio_s": 4.5, "sentences": 2}


def test_turn_record_has_origin_ts_and_clear_writes_an_event(session, events, sink):
    session.handle({"type": "send_text", "text": "Hi"})
    wait_for(lambda: any("turn_id" in r and "event" not in r for r in sink))
    rec = next(r for r in sink if "event" not in r)
    assert rec["origin_ts"] <= rec["ts"]
    session.handle({"type": "clear"})
    wait_for(lambda: any(r.get("event") == "conversation_cleared" for r in sink))



def test_reasoning_setting_needs_a_cloud_llm(session, backend, events):
    session.handle({"type": "update_settings", "reasoning": "high"})
    assert events[-1]["code"] == "bad_settings" and "cloud" in events[-1]["message"]
    assert session.config()["llm_reasoning"] is False


def test_reasoning_setting_goes_to_the_backend(session, backend, events):
    backend.supports_reasoning, backend.reasoning = True, "off"
    assert session.config()["llm_reasoning"] is True and session.config()["defaults"]["reasoning"] == "off"
    session.handle({"type": "update_settings", "reasoning": "loud"})
    assert events[-1]["code"] == "bad_settings" and backend.reasoning == "off"
    session.handle({"type": "update_settings", "reasoning": "medium"})
    wait_for(lambda: backend.reasoning == "medium")
    assert session.config()["defaults"]["reasoning"] == "medium"
    assert session.config()["sonya_prompt"].startswith("তুমি সোনিয়া")


def _flaky(backend, fails):
    """The backend's first `fails` replies raise before any text, later ones reply."""
    def stream(messages, params, stop_event):
        backend.calls.append((messages, params))
        if len(backend.calls) <= fails: raise LLMError("down")
        yield from backend.chunks
    backend.stream = stream

def _clip(tmp_path):
    import wave
    path = tmp_path / "apology.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(b"\x01\x00" * 2400)
    return path

def test_llm_retry_recovers_without_an_error(make, backend, events, conv):
    _flaky(backend, 1); s = make(llm_retries=1)
    s.handle({"type": "send_text", "text": "x"}); wait_for(lambda: events and events[-1].get("state") == "idle")
    assert len(backend.calls) == 2 and "error" not in types(events)
    assert conv.turns == [("x", "Hello there.")]

def test_llm_failing_twice_plays_the_apology_clip(make, backend, events, stream, audio, tmp_path):
    _flaky(backend, 5); s = make(llm_retries=1, apology_clip=("দুঃখিত", _clip(tmp_path)))
    s.handle({"type": "send_text", "text": "x"}); wait_for(lambda: events and events[-1].get("state") == "idle")
    assert len(backend.calls) == 2
    assert audio.pcm and stream.fed_text is None          # the cached clip, nothing synthesized
    assert any(e["type"] == "error" and e["code"] == "llm_error" for e in events)
    assert {"type": "assistant_done", "text": "দুঃখিত", "interrupted": False, "heard": None} in events

def test_no_retry_by_default_and_apology_text_is_spoken(make, backend, events, stream):
    _flaky(backend, 5); s = make(apology_text="দুঃখিত")
    s.handle({"type": "send_text", "text": "x"}); wait_for(lambda: events and events[-1].get("state") == "idle")
    assert len(backend.calls) == 1 and stream.fed_text == "দুঃখিত"


# ---------- clear mid-turn and wait_idle (the real-estate service reuses a session for the next call) ----------

def test_a_turn_cleared_midway_keeps_nothing(gated_session, backend, events, conv, sink):
    s = gated_session
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    s.handle({"type": "stop_speaking"}); s.handle({"type": "clear"})
    assert s.wait_idle(2.0) is True
    assert conv.turns == []
    assert "assistant_done" not in types(events) and "metrics" not in types(events)
    assert not any("turn_id" in r and "event" not in r for r in sink)
    backend.gate.set()
    s.handle({"type": "send_text", "text": "Again"}); wait_for(lambda: "assistant_done" in types(events))
    assert conv.turns == [("Again", "Hello there.")]

def test_wait_idle_times_out_while_a_turn_runs(gated_session, backend, events):
    gated_session.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    assert gated_session.wait_idle(0.1) is False
    backend.gate.set()
    assert gated_session.wait_idle(2.0) is True
    assert "assistant_done" in types(events)

def test_wait_idle_on_an_idle_session_returns_at_once(session):
    started = time.monotonic()
    assert session.wait_idle(1.0) is True and time.monotonic() - started < 0.5

def test_a_greeting_cleared_midway_keeps_nothing(session, stream, events, conv, tmp_path):
    stream.greeting = lambda: (GREETING, greeting_wav(tmp_path, seconds=3))
    session.handle({"type": "start_call"}); wait_for(lambda: "speaking" in [e.get("state") for e in events])
    session.handle({"type": "stop_speaking"}); session.handle({"type": "clear"})
    assert session.wait_idle(2.0) is True
    assert "assistant_done" not in types(events)
    assert [m["role"] for m in conv.messages("x")] == ["system", "user"]


# ---------- service hooks (realestate revoice): transcript_hook, turn_assist, join_unanswered ----------

@pytest.mark.texts(["phone 123"])
def test_transcript_hook_corrects_the_voice_turn(session_with_texts, backend, events):
    s = session_with_texts; s.transcript_hook = lambda text, audio: text.replace("123", "01712345678")
    s.handle({"type": "start_listening"}); wait_for(lambda: backend.calls)
    assert backend.calls[0][0][-1]["content"] == "phone 01712345678"
    assert next(e for e in events if e["type"] == "user_transcript")["text"] == "phone 01712345678"

@pytest.mark.texts(["hello there"])
def test_a_failing_transcript_hook_keeps_the_text(session_with_texts, backend):
    session_with_texts.transcript_hook = lambda text, audio: 1 / 0
    session_with_texts.handle({"type": "start_listening"}); wait_for(lambda: backend.calls)
    assert backend.calls[0][0][-1]["content"] == "hello there"

class Helper:
    """A turn_assist helper: says its line at once, or when the reply's tools are about to run."""
    def __init__(self, say, at_once): self.say, self.at_once, self.log = say, at_once, []
    def start(self):
        if self.at_once: self.log.append(self.say("দেখছি।"))
        return self
    def plan(self, done): done(None)
    def tools(self, calls):
        self.log.append([c["name"] for c in calls])
        if not self.at_once: self.log.append(self.say("অফার দেখছি।"))
    def stop(self): self.log.append("stop")
    def record(self): return {"next": "search_offers"}

def _helped(make, audio, steps, at_once=False):
    s = make(shop=MockShop.load(), tools_enabled=True); leads, helpers = [], []
    audio.play_lead = lambda pcm, on_first: leads.append(pcm)
    s.stream.engine = NS(speak_aside=lambda text: text.encode())
    s.turn_assist = lambda messages, say: helpers.append(Helper(say, at_once)) or helpers[-1].start()
    s.backend = ToolBackend(steps)
    return s, leads, helpers

def test_a_quick_line_is_heard_but_stays_out_of_the_reply(make, conv, audio, sink):
    s, leads, helpers = _helped(make, audio, [[OFFERS], ["অফার আছে।"]], at_once=True)
    s.handle({"type": "send_text", "text": "অফার?"}); wait_for(lambda: sink and helpers[0].log[-1:] == ["stop"])
    assert leads == ["দেখছি।".encode()] and conv.turns[-1][1] == "অফার আছে।"
    assert helpers[0].log == [True, ["get_offers"], "stop"]
    assert sink[0]["filler"] is True and sink[0]["assist"]["next"] == "search_offers" and "at_ms" in sink[0]["assist"]

def test_no_quick_line_after_the_reply_has_begun(make, audio, sink):
    s, leads, helpers = _helped(make, audio, [["দেখছি। ", OFFERS], ["আছে।"]])
    s.handle({"type": "send_text", "text": "অফার?"}); wait_for(lambda: sink)
    assert leads == [] and sink[0]["filler"] is False and helpers[0].log[:2] == [["get_offers"], False]

def test_without_the_jev_pipeline_the_fixed_clip_plays_once(make, conv, audio, sink):
    s = make(shop=MockShop.load(), tools_enabled=True); leads = []
    audio.play_lead = lambda pcm, on_first: leads.append(pcm)
    s.tool_filler = lambda names: b"pcm" if names == ["get_offers"] else None
    s.backend = ToolBackend([[OFFERS], [dict(OFFERS, id="c2")], ["অফার আছে।"]])
    s.handle({"type": "send_text", "text": "অফার?"}); wait_for(lambda: sink)
    assert leads == [b"pcm"] and conv.turns[-1][1] == "অফার আছে।"
    assert sink[0]["filler"] is True and "assist" not in sink[0]

def test_a_voice_without_quick_lines_keeps_the_fixed_clip(make, audio, sink):
    s, leads, helpers = _helped(make, audio, [[OFFERS], ["আছে।"]])
    s.stream.engine = object(); s.tool_filler = lambda names: b"pcm"
    s.handle({"type": "send_text", "text": "অফার?"}); wait_for(lambda: sink)
    assert leads == [b"pcm"] and helpers[0].log[:2] == [["get_offers"], False]

def test_the_jev_pipeline_is_a_setting_off_by_default(make, events):
    s = make(shop=MockShop.load(), tools_enabled=True)
    assert s.config()["defaults"]["jev"] is False and s.config()["jev_available"] is False
    s.handle({"type": "update_settings", "jev": True})
    assert events[-1]["code"] == "bad_settings" and s.turn_assist is None
    helper = lambda messages, say: None
    s.jev_factory = lambda: helper
    s.handle({"type": "update_settings", "jev": True})
    assert s.turn_assist is helper and s.config()["defaults"]["jev"] is True
    s.handle({"type": "update_settings", "jev": False})
    assert s.turn_assist is None

def test_quick_replies_switched_off_say_nothing(make, conv, audio, sink, events):
    s = make(shop=MockShop.load(), tools_enabled=True); leads, given = [], []
    audio.play_lead = lambda pcm, on_first: leads.append(pcm)
    s.stream.engine = object(); s.tool_filler = lambda names: b"pcm"
    s.turn_assist = lambda messages, say: given.append(say) or Helper(say, at_once=False)
    assert s.config()["defaults"]["quick_replies"] is True
    s.handle({"type": "update_settings", "quick_replies": "no"})
    assert events[-1]["code"] == "bad_settings" and s.quick_replies is True
    s.handle({"type": "update_settings", "quick_replies": False})
    assert s.config()["defaults"]["quick_replies"] is False and s.turn_assist is not None
    s.backend = ToolBackend([[OFFERS], ["অফার আছে।"]])
    s.handle({"type": "send_text", "text": "অফার?"}); wait_for(lambda: sink)
    assert given == [None] and leads == [] and sink[0]["filler"] is False
    assert conv.turns[-1][1] == "অফার আছে।"

def test_a_helper_that_cannot_start_leaves_the_reply_alone(make, conv, audio, sink):
    s, leads, _ = _helped(make, audio, [["জি।"]])
    s.turn_assist = lambda messages, say: 1 / 0
    s.handle({"type": "send_text", "text": "হাই"}); wait_for(lambda: sink)
    assert conv.turns[-1][1] == "জি।" and "assist" not in sink[0]

def test_an_utterance_interrupted_before_any_reply_joins_the_next_one(gated_session, backend, conv, events):
    s = gated_session; s.join_unanswered = True
    s.handle({"type": "send_text", "text": "I want a flat"}); wait_for(lambda: "assistant_delta" in types(events))
    turn = events[0]["turn_id"]
    s.handle({"type": "playback_cut", "turn_id": turn, "heard": ""}); s.handle({"type": "stop_speaking"})
    s.handle({"type": "playback_cut", "turn_id": turn, "heard": ""})
    wait_for(lambda: "assistant_done" in types(events) and events[-1].get("state") == "idle")
    assert conv.turns == []
    backend.gate.set(); s.handle({"type": "send_text", "text": "in Dhanmondi"}); wait_for(lambda: conv.turns)
    assert conv.turns[0][0] == "I want a flat in Dhanmondi"


# ---------- whose turns are answered: the first turn's speaker, and a takeover ----------

def first_turn_session(make, diar, events, takeover=0):
    s = diar_session(make, diar); s.diar_first_turn, s.diar_takeover_turns = True, takeover
    turn_on(s, events); s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    return s

def say_as(s, diar, recorder, events, speaker, text):
    diar.speaker = speaker; diar.pos += 16000; diar.cov = diar.pos
    s.on_recording_start(); diar.pos += 16000; diar.cov = diar.pos; s.on_recording_stop(); recorder.texts.append(text)
    ev = wait_for(lambda: next((e for e in events if e["type"] == "user_transcript" and e["text"] == text), None))
    s.wait_idle(2); return ev.get("ignored", False)

def test_the_first_turns_speaker_is_the_customer(make, diar, events, recorder):
    s = first_turn_session(make, diar, events)
    assert [say_as(s, diar, recorder, events, spk, f"turn {i} here") for i, spk in enumerate((1, 0, 1, None))] \
        == [False, True, False, False]
    s.handle({"type": "clear"})                                          # the next call: anyone may be the customer
    assert say_as(s, diar, recorder, events, 0, "another caller here") is False

def test_a_speaker_takes_over_after_repeated_utterances(make, diar, events, recorder):
    s = first_turn_session(make, diar, events, takeover=3)
    speakers = (0, 1, 1, 0, 1, 1, 1, 1, 0)
    assert [say_as(s, diar, recorder, events, spk, f"turn {i} here") for i, spk in enumerate(speakers)] \
        == [False, True, True, False, True, True, False, False, True]

class FakeIsolator(FakeDiarizer):
    """An isolator that decides on its own (realestate revoice.isolation.NearVoice): judge_turn and interrupts."""
    def __init__(self): super().__init__(); self.near = False; self.judged = []
    def judge_turn(self, s, e, text): self.judged.append((s, e, text)); return self.speaker, "-42 dB"
    def interrupts(self, onset): return self.near

def test_an_isolator_judges_the_turn_and_says_why(make, events, recorder, sink):
    iso = FakeIsolator(); iso.pos = iso.cov = 16000; iso.speaker = 1
    s = listening_diar_session(make, iso, events); ev = voice_turn(s, recorder, events, "Not you")
    assert ev["ignored"] is True and ev["note"] == "-42 dB" and iso.windows == []
    assert iso.judged == [(16000 - 3200, 16000, "Not you")]
    assert wait_for(lambda: next((x for x in sink if x.get("event") == "diar_ignored"), None))["note"] == "-42 dB"

def test_an_isolator_listens_for_an_interruption_as_long_as_the_speech_lasts(make, events, sink):
    iso = FakeIsolator(); iso.pos = 32000
    s = armed_diar(make, iso, events, "onset", wait_ms=0); s.on_recording_start(); time.sleep(0.2)
    assert "barge_in" not in types(events)
    iso.near = True; wait_for(lambda: "barge_in" in types(events))         # the customer joined in

def test_an_isolator_rejects_a_voice_that_never_came_near(make, events, sink, backend):
    iso = FakeIsolator(); iso.pos = 32000
    s = armed_diar(make, iso, events, "onset"); s.on_recording_start(); time.sleep(0.1)
    s.on_recording_stop(); wait_for(lambda: not s._barge_checking)
    backend.gate.set(); r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["diar_rejects"] == 1 and r["interrupted"] is False

def test_barge_before_the_first_turn_fires_for_anyone(make, diar, events):
    diar.pos = 32000; diar.shares = [0.0]
    def factory(on_error): diar.on_error = on_error; return diar
    s = make(diarizer_factory=factory); s.diar_first_turn = True
    turn_on(s, events); s.handle({"type": "update_settings", "barge_in_mode": "onset", "barge_in_min_ms": 0})
    s.handle({"type": "start_listening"}); wait_for(lambda: s.audio.recorder.waiting)
    s.backend.gate = threading.Event()
    s.handle({"type": "send_text", "text": "Hi"}); wait_for(lambda: "assistant_delta" in types(events))
    s.on_recording_start(); wait_for(lambda: "barge_in" in types(events))
    s.backend.gate.set()


def test_the_speaker_check_does_not_wait_for_the_closing_silence(make, diar, events, recorder, sink):
    recorder.post_speech_silence_duration = 0.6
    diar.pos, diar.cov = 32000, 32000 - 4800                             # 0.3 s behind, all of it silence
    s = listening_diar_session(make, diar, events)
    s.on_recording_start(); diar.pos, diar.cov = 64000, 64000 - 4800
    s.on_recording_stop(); recorder.texts.append("Hello there")
    assert wait_for(lambda: next((e for e in events if e["type"] == "user_transcript"), None))["speaker"] == 0
    r = wait_for(lambda: next((x for x in sink if "event" not in x), None))
    assert r["spans"]["diar_wait_ms"] < 20 and diar.windows[0] == (32000 - 3200, 64000 - 8000)
