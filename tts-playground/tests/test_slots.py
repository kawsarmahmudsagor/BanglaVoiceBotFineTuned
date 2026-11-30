import json
from pathlib import Path

import numpy as np
import pytest

import registry
import runlog
from client import WorkerClient
from registry import BUILTIN_REF, UPLOAD, Entry, Ref, Remote
from slots import (HISTORY_HEADERS, SENTENCE_HEADERS, NotReady, Slot, history_row, metrics_md,
                   resolve_ref, sentence_rows)
from speak import SpeakResult
from test_client import fake_cmd

F5_ENTRY = Entry("Base · f5", "f5", "base-f5", None, None)
F5_RUN_ENTRY = Entry("FT · f5 · r-1", "f5", "/runs/r-1/export/f5", None, "r-1")
COSY_ENTRY = Entry("Base · cosy", "cosyvoice", "base-cosy", None, None)
CB_ENTRY = Entry("Base · chatterbox", "chatterbox", "base-cb", None, None)
DOC_REF = Ref("Docs · x", None, "লেখা", Remote("org/m", "x.wav", "rev"))
# RealtimeTTS merges sentences shorter than minimum_sentence_length (10), so test sentences are longer.
TWO = "আমি ভাত খাই আজ। তুমি কি চা খাও?"


@pytest.fixture
def log_path(tmp_path, monkeypatch):
    p = tmp_path / "tts.jsonl"
    monkeypatch.setattr(runlog, "LOG_PATH", p)
    return p


@pytest.fixture
def spawned():
    return []


@pytest.fixture
def flags():
    return []


@pytest.fixture
def slot(tmp_path, spawned, flags, log_path):
    def spawn(family):
        client = WorkerClient(fake_cmd(*flags), tmp_path / f"worker-{len(spawned)}.log")
        spawned.append(client)
        return client

    s = Slot("A", tmp_path, tmp_path / "logs", spawn=spawn)
    yield s
    s.close()
    for c in spawned:
        c.close()


@pytest.fixture
def ref(tmp_path):
    return Ref("spk", tmp_path / "spk.wav", "রেফারেন্সের লেখা")


def records(log_path, event):
    return [r for r in map(json.loads, log_path.read_text(encoding="utf-8").splitlines())
            if r["event"] == event]


def test_speak_requires_model_and_ref(slot, ref):
    with pytest.raises(NotReady, match="Load a model first."):
        next(slot.speak("ক", ref, 0, 32))
    slot.load(F5_ENTRY, ref)
    with pytest.raises(NotReady, match="Pick a reference clip"):
        next(slot.speak("ক", None, 0, 32))


def test_load_reuses_worker_for_same_family(slot, ref, spawned):
    slot.load(F5_ENTRY, ref)
    slot.load(F5_RUN_ENTRY, ref)
    assert len(spawned) == 1 and slot.entry == F5_RUN_ENTRY


def test_load_other_family_replaces_worker(slot, ref, spawned):
    slot.load(F5_ENTRY, ref)
    slot.load(COSY_ENTRY, ref)
    assert len(spawned) == 2 and not spawned[0].alive() and spawned[1].alive()


def test_load_status_and_log(slot, ref, log_path):
    status = slot.load(F5_ENTRY, ref)
    assert status.startswith("loaded Base · f5 on fake in ") and ", warm-up " in status
    rec = records(log_path, "load")[-1]
    assert rec["slot"] == "A" and rec["family"] == "f5" and rec["ckpt"] == "base-f5"
    assert rec["sample_rate"] == 16000 and rec["gpu"] == "fake" and rec["warmup_s"] >= 0


def test_warmup_not_in_speak_audio(slot, ref):
    slot.load(F5_ENTRY, ref)
    out = list(slot.speak("এক।", ref, 0, 32))
    assert len(out) == 4


def test_speak_log_carries_gpu_from_load(slot, ref, log_path):
    slot.load(F5_ENTRY, ref)
    list(slot.speak("আমি ভাত খাই আজ।", ref, 1, 32))
    rec = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert rec["event"] == "speak" and rec["gpu"] == "fake"


def test_speak_streams_and_logs_meta(slot, ref, log_path):
    slot.load(F5_ENTRY, ref)
    out = list(slot.speak(TWO, ref, 7, 16, ab_id="ab-1"))
    chunks, res = out[:-1], out[-1]
    assert len(chunks) == 6 and all(c.dtype == np.int16 for c in chunks)
    assert isinstance(res, SpeakResult) and len(res.sentences) == 2 and res.errors == []
    rec = records(log_path, "speak")[-1]
    assert rec["slot"] == "A" and rec["label"] == "Base · f5" and rec["ab_id"] == "ab-1"
    assert rec["ref"] == str(ref.wav) and rec["seed"] == 7 and rec["nfe_step"] == 16


def test_closing_speak_early_stops_stream(slot, ref):
    slot.load(F5_ENTRY, ref)
    gen = slot.speak(TWO, ref, 0, 32)
    assert next(gen).dtype == np.int16
    gen.close()
    assert not slot._speaker._stream.is_playing()
    res = list(slot.speak(TWO, ref, 0, 32))[-1]
    assert len(res.sentences) == 2 and res.audio_s == pytest.approx(0.6)


def test_speak_after_worker_died_needs_load(slot, ref, spawned):
    slot.load(F5_ENTRY, ref)
    spawned[0].close()
    with pytest.raises(NotReady, match="Load a model first."):
        next(slot.speak(TWO, ref, 0, 32))
    assert slot.entry is None


def test_upload_ref_logged_as_upload(slot, tmp_path, log_path, ref):
    slot.load(F5_ENTRY, ref)
    up = resolve_ref(UPLOAD, [], str(tmp_path / "u.wav"), " লেখা ")
    list(slot.speak(TWO, up, 0, 32))
    assert records(log_path, "speak")[-1]["ref"] == "upload"


def test_resolve_ref_upload_needs_text():
    assert resolve_ref(UPLOAD, [], "/x.wav", "  ") is None


def test_resolve_ref_choices(ref):
    assert resolve_ref("spk", [ref], None, "") == ref
    assert resolve_ref("other", [ref], None, "") is None
    assert resolve_ref(UPLOAD, [ref], None, "লেখা") is None
    assert resolve_ref(UPLOAD, [], "/x.wav", " লেখা ") == Ref("upload", Path("/x.wav"), "লেখা")


def test_result_tables(slot, ref):
    slot.load(F5_ENTRY, ref)
    res = list(slot.speak(TWO, ref, 0, 32))[-1]
    rows = sentence_rows(res)
    assert len(rows) == 2 and all(len(r) == len(SENTENCE_HEADERS) for r in rows)
    assert rows[0][0] == 1 and rows[0][4] == pytest.approx(0.3)
    row = history_row("A", "Base · f5", ref, res)
    assert len(row) == len(HISTORY_HEADERS) and row[:5] == ["A", "Base · f5", "spk", len(TWO), 2]
    assert "first audio" in metrics_md(res) and "error" not in metrics_md(res)


def test_stop_then_speak_immediately(slot, ref):
    slot.load(F5_ENTRY, ref)
    gen = slot.speak(TWO, ref, 0, 32)
    next(gen)
    slot.stop()
    out = list(slot.speak(TWO, ref, 0, 32))
    assert len(out) == 7 and out[-1].errors == [] and len(out[-1].sentences) == 2
    gen.close()


def test_abandoned_speak_then_speak_again(slot, ref):
    """A cancelled UI event may leave its generator suspended, never closed: the next Speak must still work."""
    slot.load(F5_ENTRY, ref)
    old = slot.speak(TWO, ref, 0, 32)
    next(old)
    new = slot.speak(TWO, ref, 0, 32)
    first = next(new)
    old.close()  # late close (garbage collection) of the old run must not stop the new one
    out = [first, *new]
    assert len(out) == 7 and out[-1].errors == [] and out[-1].audio_s == pytest.approx(0.6)


def test_worker_dies_mid_speak_unloads_slot(slot, ref, flags):
    flags += ["--crash-on", "crash"]
    assert slot.status == "Not loaded."
    slot.load(F5_ENTRY, ref)
    assert slot.status.startswith("loaded Base · f5")
    out = list(slot.speak("এটি ঠিক আছে ভাই। crash বলে আরেকটি বাক্য।", ref, 0, 32))
    assert len(out) == 4 and out[-1].errors and slot.entry is None
    assert slot.status.startswith("unloaded: the worker for Base · f5 exited")


def test_builtin_voice_sends_empty_ref_wav(slot, log_path):
    slot.load(CB_ENTRY, BUILTIN_REF)
    assert ", warm-up " in slot.status and "failed" not in slot.status
    out = list(slot.speak(TWO, BUILTIN_REF, 0, 32))
    assert out[-1].errors == [] and slot._engine._ref["ref_wav"] == ""
    assert records(log_path, "speak")[-1]["ref"] == "builtin"


def test_docs_ref_is_downloaded_before_speaking(slot, ref, tmp_path, log_path, monkeypatch):
    got = []
    monkeypatch.setattr(registry, "_download", lambda remote: got.append(remote) or tmp_path / "doc.wav")
    slot.load(F5_ENTRY, DOC_REF)
    list(slot.speak(TWO, DOC_REF, 0, 32))
    assert got == [DOC_REF.remote, DOC_REF.remote]  # warm-up, then speak
    assert records(log_path, "speak")[-1]["ref"] == str(tmp_path / "doc.wav")
    assert slot._engine._ref["ref_wav"] == str(tmp_path / "doc.wav")


def test_docs_ref_download_failure(slot, monkeypatch):
    def fail(remote):
        raise OSError("offline")

    monkeypatch.setattr(registry, "_download", fail)
    status = slot.load(F5_ENTRY, DOC_REF)
    assert status.startswith("loaded Base · f5") and "warm-up failed: could not download" in status
    with pytest.raises(NotReady, match="could not download the reference clip 'Docs · x': offline"):
        next(slot.speak(TWO, DOC_REF, 0, 32))
