"""Start call greeting: the voice's reference clip, sent as ready PCM (no synthesis)."""
import numpy as np
import soundfile as sf

from voicebot.audio_io import BrowserAudio
from voicebot.greeting import clip_pcm
from test_session import (audio, backend, conv, events, make, recorder, sink, stream, timer,  # noqa: F401
                          greeting_wav, types, wait_for, GREETING)


def test_clip_pcm_is_mono_s16_at_the_output_rate(tmp_path):
    p = tmp_path / "a.wav"
    t = np.linspace(0, 1, 16000, endpoint=False)
    sf.write(p, np.stack([0.5 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1), 16000)
    pcm = clip_pcm(p, 24000, 1)
    a = np.frombuffer(pcm, "<i2")
    assert len(a) == 24000
    assert 0.45 * 32767 < np.abs(a).max() <= 0.5 * 32767 + 2


def test_clip_pcm_duplicates_mono_for_stereo_output(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.full(2400, 0.25), 24000)
    a = np.frombuffer(clip_pcm(p, 24000, 2), "<i2")
    assert len(a) == 4800 and (a[0::2] == a[1::2]).all() and abs(int(a[0]) - 8192) <= 1


def test_browser_audio_play_pcm_sends_everything_and_returns_seconds():
    sent, firsts = [], []
    audio = BrowserAudio(None, {"sample_rate": 24000})
    audio.set_sink(sent.append)
    pcm = b"\x01\x00" * 36000
    assert audio.play_pcm(pcm, lambda: firsts.append(1)) == 1.5
    assert b"".join(sent) == pcm and len(sent) > 1 and firsts == [1]


def test_browser_audio_play_pcm_stops_after_a_cut():
    sent = []
    audio = BrowserAudio(None, {"sample_rate": 24000})
    audio.set_sink(lambda b: (sent.append(b), audio.cut()))   # the user cuts right after the first chunk
    assert audio.play_pcm(b"\x00\x00" * 48000, lambda: None) < 0.2 and len(sent) == 1


def test_browser_audio_play_pcm_without_a_sink_sends_nothing():
    audio = BrowserAudio(None, {"sample_rate": 24000})
    assert audio.play_pcm(b"\x00\x00" * 2400, lambda: None) == 0.0


# ---------- synthesized greeting (greeting_mode "text") and the TTS text hook ----------

PERSONAL = "আসসালামু আলাইকুম রহিম সাহেব"

def _done(events):
    wait_for(lambda: "assistant_done" in types(events) and events[-1].get("state") == "idle")


def test_start_call_text_mode_speaks_given_text(make, stream, audio, events, conv, backend):
    s = make()
    conv.add_exchange("old", "old reply")
    s.handle({"type": "start_call", "greeting_mode": "text", "greeting_text": PERSONAL})
    _done(events)
    assert stream.text() == PERSONAL and "pcm" not in audio.log and backend.calls == []
    order = [t for t in types(events) if t != "status"]
    assert order[0] == "assistant_start" and order[-1] == "assistant_done"
    assert next(e for e in events if e["type"] == "assistant_done")["text"] == PERSONAL
    assert conv.messages("x")[1] == {"role": "assistant", "content": PERSONAL}
    assert conv.turns == []


def test_clip_mode_falls_back_to_text_without_clip(make, stream, audio, events):
    s = make()
    s.handle({"type": "start_call", "greeting_mode": "clip", "greeting_text": PERSONAL})
    _done(events)
    assert stream.text() == PERSONAL and "pcm" not in audio.log


def test_clip_mode_default_unchanged(make, stream, audio, events, tmp_path):
    s = make()
    stream.greeting = lambda: (GREETING, greeting_wav(tmp_path))
    s.handle({"type": "start_call"})
    _done(events)
    assert "pcm" in audio.log and stream.it is None and stream.consumed == []


def test_tts_text_hook_changes_spoken_text_only(make, stream, events, conv):
    s = make(tts_text_hook=lambda t: t.replace("০১৭", "শূন্য এক সাত"))
    s.handle({"type": "start_call", "greeting_mode": "text", "greeting_text": "ফোন ০১৭ নম্বর"})
    _done(events)
    assert stream.text() == "ফোন শূন্য এক সাত নম্বর"
    assert next(e for e in events if e["type"] == "assistant_done")["text"] == "ফোন ০১৭ নম্বর"
    assert conv.messages("x")[1]["content"] == "ফোন ০১৭ নম্বর"


def test_tts_text_hook_applies_to_replies(make, stream, events, backend, conv):
    backend.chunks = ["নম্বর ০১৭", " ঠিক।"]
    s = make(tts_text_hook=lambda t: t.replace("০১৭", "শূন্য এক সাত"))
    s.handle({"type": "send_text", "text": "x"})
    _done(events)
    assert stream.text() == "নম্বর শূন্য এক সাত ঠিক।"
    assert next(e for e in events if e["type"] == "assistant_done")["text"] == "নম্বর ০১৭ ঠিক।"
    assert conv.turns[-1][1] == "নম্বর ০১৭ ঠিক।"


def test_tts_text_hook_sees_a_number_split_across_chunks(make, stream, events, backend, conv):
    backend.chunks = ["নম্বর ০১", "৭১১", " ঠিক।", " ২৫,০", "০০ টাকা"]
    s = make(tts_text_hook=lambda t: t.replace("০১৭১১", "শূন্য এক সাত এক এক").replace("২৫,০০০", "পঁচিশ হাজার"))
    s.handle({"type": "send_text", "text": "x"})
    _done(events)
    assert stream.text() == "নম্বর শূন্য এক সাত এক এক ঠিক। পঁচিশ হাজার টাকা"
    assert conv.turns[-1][1] == "নম্বর ০১৭১১ ঠিক। ২৫,০০০ টাকা"


def test_tts_text_hook_failure_speaks_the_original(make, stream, events, backend, conv):
    def boom(t): raise ValueError("bad")
    backend.chunks = ["নম্বর ০১৭।", " ঠিক"]
    s = make(tts_text_hook=boom)
    s.handle({"type": "send_text", "text": "x"})
    _done(events)
    assert stream.text() == "নম্বর ০১৭। ঠিক" and "error" not in types(events)
    s.handle({"type": "start_call", "greeting_mode": "text", "greeting_text": PERSONAL})
    wait_for(lambda: conv.greeting == PERSONAL)
    assert stream.text() == PERSONAL


def test_say_line_speaks_without_touching_the_conversation(make, stream, events, conv, backend):
    s = make()
    conv.set_greeting(PERSONAL)
    conv.add_exchange("old", "old reply")
    assert s.say_line("শুনতে পাচ্ছেন?")
    _done(events)
    assert stream.text() == "শুনতে পাচ্ছেন?" and backend.calls == []
    assert conv.greeting == PERSONAL and len(conv.turns) == 1


def test_say_line_waits_for_no_turn(make):
    s = make()
    with s._turn_lock:
        assert s.say_line("শুনতে পাচ্ছেন?") is False
