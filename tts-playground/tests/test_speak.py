import json

import pytest
import soundfile as sf

import runlog
from speak import Speaker


# RealtimeTTS merges sentences shorter than minimum_sentence_length (10), so test sentences are longer.
SENTS = ["আমি ভাত খাই আজ।", "তুমি কি চা খাও?"]
TWO = " ".join(SENTS)


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    p = tmp_path / "tts.jsonl"
    monkeypatch.setattr(runlog, "LOG_PATH", p)
    return p


@pytest.fixture
def speaker(engine, tmp_path, log_path):
    return Speaker(engine, tmp_path / "audio")


@pytest.fixture
def speaker_fail_on_boom(engine_fail_on_boom, tmp_path, log_path):
    return Speaker(engine_fail_on_boom, tmp_path / "audio")


def test_speak_streams_and_measures(speaker, log_path):
    out = list(speaker.run(TWO, {"slot": "A"}))
    res = out[-1]
    chunks = out[:-1]
    assert len(chunks) == 6 and [s.text for s in res.sentences] == SENTS
    assert 0 < res.first_audio_ms <= res.total_ms and res.audio_s == pytest.approx(0.6)
    assert res.wav_path.exists() and sf.info(res.wav_path).samplerate == 16000
    assert res.rtf is not None and res.errors == []
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["event"] == "speak" and rec["slot"] == "A" and rec["audio_file"] == str(res.wav_path)
    assert "wav_path" not in rec
    # per-sentence times are relative to the start of the speak, in ms; total = last sentence done
    sents = rec["sentences"]
    assert all(0 <= s["start_ms"] <= s["first_chunk_ms"] <= s["end_ms"] < 60_000 for s in sents)
    assert rec["total_ms"] == pytest.approx(max(s["end_ms"] for s in sents), abs=0.2)
    assert {"start", "first_chunk", "end"}.isdisjoint(sents[0])


def test_speak_empty_text(speaker, log_path):
    out = list(speaker.run("   ", {"slot": "A"}))
    assert len(out) == 1 and out[0].errors == ["nothing to speak"]
    assert not log_path.exists()


def test_speak_continues_after_sentence_error(speaker_fail_on_boom):
    res = list(speaker_fail_on_boom.run("boom বলে একটি বাক্য। এটি ঠিক আছে ভাই।", {"slot": "A"}))[-1]
    assert len(res.errors) == 1 and res.audio_s == pytest.approx(0.3)


def test_speak_twice_resets_state(speaker):
    list(speaker.run(SENTS[0], {"slot": "A"}))
    res = list(speaker.run(SENTS[1], {"slot": "B"}))[-1]
    assert [s.text for s in res.sentences] == [SENTS[1]] and res.wav_path.name.endswith("-B.wav")
