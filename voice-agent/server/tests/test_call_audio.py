import time

import numpy as np
import pytest

from voicebot.audio_io import BrowserAudio
from voicebot.call_audio import CallRecorder, ConversationAudio, Timeline, _Resampler
from voicebot.conversation_files import ConversationLog

sf = pytest.importorskip("soundfile")
R = 16000   # the file's rate here: the mic's own, so samples can be compared exactly


def pcm(seconds, value, rate=R):
    return np.full(int(round(seconds * rate)), value, dtype="<i2").tobytes()


class Tape:
    def __init__(self, rate=R):
        self.blocks = []
        self.t = Timeline(rate, self.blocks.append)

    def talk(self, start, end, value=100):
        """The mic from start to end, in 40 ms frames that arrive when they end."""
        for i in range(round((end - start) / 0.04)):
            self.t.mic(start + (i + 1) * 0.04, pcm(0.04, value))

    def result(self, at):
        self.t.finish(at)
        return np.concatenate(self.blocks)


def test_reply_is_placed_where_it_plays_and_keeps_its_samples():
    tape = Tape()
    tape.talk(0, 1)
    speech = np.arange(1, 2 * R + 1, dtype="<i2")
    tape.t.bot(1.0, speech[:R].tobytes(), R)      # two seconds of sound, sent within 10 ms
    tape.t.bot(1.01, speech[R:].tobytes(), R)
    tape.talk(1, 4)
    out = tape.result(4.0)
    assert len(out) == 4 * R and (out[:, 0] == 100).all()
    first = np.flatnonzero(out[:, 1])[0]
    assert abs(first - R) <= 1
    assert (out[first:first + 2 * R, 1] == speech).all() and not out[first + 2 * R:, 1].any()


def test_an_interruption_removes_what_was_not_played():
    tape = Tape()
    tape.talk(0, 0.4)
    tape.t.bot(0.4, pcm(5, 7), R)
    tape.talk(0.4, 1.4)
    tape.t.cut(1.4)
    tape.t.bot(2.0, pcm(0.5, 9), R)
    tape.talk(1.4, 3)
    bot = tape.result(3.0)[:, 1]
    assert (bot == 7).sum() == pytest.approx(R, abs=2)
    assert np.flatnonzero(bot == 9)[0] == pytest.approx(2 * R, abs=2)


def test_hanging_up_ends_the_reply_too():
    tape = Tape()
    tape.talk(0, 1)
    tape.t.bot(1.0, pcm(20, 7), R)
    assert len(tape.result(2.0)) == pytest.approx(2 * R, abs=2)


def test_mic_off_becomes_silence_but_a_late_burst_does_not():
    tape = Tape()
    tape.talk(0, 1)
    tape.talk(3, 4, value=50)                      # two seconds with the mic off
    for i in range(50):                            # two seconds of sound held up by the network, then all at once
        tape.t.mic(6.0 + i * 0.001, pcm(0.04, 60))
    tape.talk(6.0, 7.0, value=70)
    mic = tape.result(7.0)[:, 0]
    assert (mic[R + 10:3 * R - 10] == 0).all()
    assert np.flatnonzero(mic == 50)[0] == pytest.approx(3 * R, abs=2)
    assert np.flatnonzero(mic == 60)[0] == pytest.approx(4 * R, abs=0.1 * R)
    assert np.flatnonzero(mic == 70)[0] == pytest.approx(6 * R, abs=0.1 * R)


def test_a_long_idle_time_is_shortened():
    tape = Tape()
    tape.talk(0, 1)
    tape.t.flush(500)
    tape.talk(3600, 3601)
    assert len(tape.result(3601.0)) == pytest.approx(32 * R, abs=0.1 * R)


def test_flushing_during_the_call_changes_nothing():
    def run(flush):
        tape = Tape()
        for s in range(40):
            tape.talk(s, s + 1, value=s + 1)
            if s % 7 == 0:
                tape.t.bot(s + 1.0, pcm(4, 1000 + s), R)
            if s % 14 == 2:
                tape.t.cut(s + 1.0)
            if flush:
                tape.t.flush(s + 1.0)
        return tape.result(40.0), len(tape.blocks)
    (a, one), (b, many) = run(False), run(True)
    assert one == 1 and many > 20 and np.array_equal(a, b)


@pytest.mark.parametrize("a, b", [(16000, 24000), (16000, 44100), (44100, 24000)])
def test_resampling_in_chunks(a, b):
    tone = lambda rate: 10000 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    r, x, step = _Resampler(a, b), np.rint(tone(a)).astype("<i2"), a // 25
    y = np.frombuffer(b"".join(r(x[i:i + step].tobytes()) for i in range(0, len(x), step)), dtype="<i2")
    assert b - 60 <= len(y) <= b
    assert np.abs(y[100:-100] - tone(b)[100:len(y) - 100]).max() < 120


def test_recorder_saves_beside_the_transcript(tmp_path):
    clock = [100.0]
    rec = CallRecorder(tmp_path, 24000, clock=lambda: clock[0])
    for _ in range(50):
        clock[0] += 0.04
        rec.mic(pcm(0.04, 500))
    rec.bot(pcm(1, 900, 24000), 24000)
    clock[0] += 0.5
    text = tmp_path / "inbound_chat_2026-12-28_10-00-00_abc.txt"
    text.write_text("x")
    assert rec.save(lambda: text).wait(5)
    rec.mic(pcm(0.04, 1))   # after the end: ignored
    data, rate = sf.read(text.with_suffix(".flac"), dtype="int16")
    assert rate == 24000 and len(data) == pytest.approx(2.5 * 24000, abs=50)
    assert np.median(data[1000:40000, 0]) == pytest.approx(500, abs=2) and (data[-10000:, 1] == 900).all()
    assert sorted(p.suffix for p in tmp_path.iterdir()) == [".flac", ".txt"]


def test_nothing_is_left_when_nobody_spoke(tmp_path):
    rec = CallRecorder(tmp_path)
    rec.bot(pcm(0.1, 5, 24000), 24000)
    time.sleep(0.05)
    assert rec.save(lambda: None).wait(5)
    assert list(tmp_path.iterdir()) == [] and rec.path is None


def test_a_full_disk_never_reaches_the_call(tmp_path, monkeypatch):
    def full(self):
        raise OSError("no space left")
    monkeypatch.setattr(CallRecorder, "_open", full)
    rec = CallRecorder(tmp_path)
    rec.mic(pcm(1, 5))
    rec.stop()
    rec.mic(pcm(1, 5))
    assert rec.save(lambda: tmp_path / "x.txt").wait(5) and rec.path is None


class Recorder:
    def feed_audio(self, data, original_sample_rate):
        pass


def turn(text):
    return {"ts": "2026-12-28T10:00:05+00:00", "transcript": text, "reply": "জি"}


def flacs(tmp_path, n):
    end = time.time() + 5
    while time.time() < end and len(list((tmp_path / "conversations").glob("voice_*.flac"))) < n:
        time.sleep(0.02)
    return sorted(p.name for p in (tmp_path / "conversations").glob("voice_*.flac"))


def test_playground_one_file_per_conversation_and_connection(tmp_path):
    log = ConversationLog(tmp_path)
    audio = BrowserAudio(Recorder(), {"sample_rate": 24000, "channels": 1})
    audio.recording = log.audio = ConversationAudio(log.folder, log.current)
    sent = []
    audio.set_sink(sent.append)
    audio.on_client_audio(pcm(0.5, 300))
    audio.play_pcm(pcm(0.3, 800, 24000), lambda: None)
    audio.set_sink(None)                 # the page is closed; the last turn's record comes a little later
    log(turn("হ্যালো"))
    (first,) = flacs(tmp_path, 1)
    audio.set_sink(sent.append)          # reconnected: the same conversation goes on
    audio.on_client_audio(pcm(0.5, 300))
    log({"event": "conversation_cleared"})
    assert flacs(tmp_path, 2) == sorted([first, first.replace(".flac", "_2.flac")])
    audio.on_client_audio(pcm(0.5, 300))
    log(turn("নতুন"))
    audio.set_sink(None)
    names = flacs(tmp_path, 3)
    texts = {p.stem for p in (tmp_path / "conversations").glob("*.txt")}
    assert len(names) == 3 and len(texts) == 2 and {n[:-5].removesuffix("_2") for n in names} == texts
    assert b"".join(sent) == pcm(0.3, 800, 24000)


def test_a_muted_mic_is_saved_as_silence():
    got = []

    class Tap:
        def mic(self, data):
            got.append(data)
    audio = BrowserAudio(Recorder(), {"sample_rate": 24000})
    audio.recording = Tap()
    audio.mute_input(True)
    audio.on_client_audio(b"\x01\x02")
    audio.mute_input(False)
    audio.on_client_audio(b"\x01\x02")
    assert got == [b"\x00\x00", b"\x01\x02"]
