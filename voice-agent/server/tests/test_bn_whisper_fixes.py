import json
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest

from voicebot import stt
from voicebot.bn import whisper_fixes
from voicebot.bn.whisper_fixes import _quietest_split, _suspicious, join_overlap, plan_windows, recorder_kwargs
from voicebot.config import Settings

SR = 16000


@pytest.fixture
def fake_faster_whisper(monkeypatch):
    class WhisperModel:
        def __init__(self, *a, **kw):
            self.max_length = 448

    class BatchedInferencePipeline:
        def transcribe(self, audio, **kw):
            return "stock"

    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel, mod.BatchedInferencePipeline = WhisperModel, BatchedInferencePipeline
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    return mod


def seg(tokens):
    return NS(tokens=list(range(tokens)))


def test_install_sets_max_length_880(fake_faster_whisper):
    whisper_fixes.install()
    assert fake_faster_whisper.WhisperModel("x").max_length == 880


def test_install_is_idempotent(fake_faster_whisper):
    whisper_fixes.install()
    init, transcribe = fake_faster_whisper.WhisperModel.__init__, fake_faster_whisper.BatchedInferencePipeline.transcribe
    whisper_fixes.install()
    assert fake_faster_whisper.WhisperModel.__init__ is init
    assert fake_faster_whisper.BatchedInferencePipeline.transcribe is transcribe
    assert fake_faster_whisper.WhisperModel("x").max_length == 880


def test_patched_transcribe_passes_through_when_not_vad(fake_faster_whisper):
    whisper_fixes.install()
    assert fake_faster_whisper.BatchedInferencePipeline().transcribe(None, vad_filter=False) == "stock"


def test_windows_split_at_pause_and_cap_10s():
    audio = np.zeros(16 * SR, dtype=np.float32)
    regions = [(0, 6 * SR), (int(6.5 * SR), 12 * SR), (13 * SR, 16 * SR)]
    ws, forced = plan_windows(audio, regions, 10.0)
    assert all((w.end - w.start) / SR <= 10.0 for w in ws) and forced == 0
    # 6 s + 6.5-12 s fit one 10 s window? no: 12 s > 10 s, so the first pause ends window 1; the 1 s gap ends window 2
    assert [(w.start, w.end) for w in ws] == [(0, 6 * SR), (int(6.5 * SR), 12 * SR), (13 * SR, 16 * SR)]


def test_unbroken_speech_forced_split_overlaps_1s():
    audio = np.random.default_rng(0).normal(size=14 * SR).astype(np.float32)
    ws, forced = plan_windows(audio, [(0, 14 * SR)], 10.0)
    assert forced == 1 and ws[1].overlap_prev and (ws[0].end - ws[1].start) == SR
    assert ws[1].end == 14 * SR


def test_forced_split_lands_in_quiet_frame():
    audio = np.ones(14 * SR, dtype=np.float32)
    audio[int(9.3 * SR):int(9.3 * SR) + 400] = 0.0  # a gap in the last 2 s before the 10 s limit
    cut = _quietest_split(audio, 8 * SR, 10 * SR)
    assert abs(cut - int(9.3 * SR)) <= 400


def test_join_overlap_drops_repeated_words():
    # returns the new part of `nxt`; the caller appends it to `prev`
    prev = "আমি আজ বাজারে গেলাম"
    assert f"{prev} {join_overlap(prev, 'বাজারে গেলাম এবং ফিরলাম')}" == "আমি আজ বাজারে গেলাম এবং ফিরলাম"
    assert join_overlap("আমি আজ বাজারে গেলাম", "বাজারে গেলাম এবং ফিরলাম") == "এবং ফিরলাম"
    assert join_overlap("এক দুই", "তিন চার") == "তিন চার"


def test_suspicious_flags_token_cap_and_low_rate():
    assert _suspicious(seg(438), 9.0, 440) == "token_cap"
    assert _suspicious(seg(20), 3.0, 440) == "low_rate"
    assert _suspicious(seg(60), 2.0, 440) is None
    assert _suspicious(seg(60), 3.0, 440) is None


def test_recorder_kwargs_bangla():
    assert recorder_kwargs(NS(language=None)) == {"language": "bn", "ensure_sentence_ends_with_period": False,
                                                  "beam_size": 5, "batch_size": 16}
    assert recorder_kwargs(None)["language"] == "bn"


def test_make_recorder_uses_bangla_kwargs():
    class Rec:
        def __init__(self, **kw):
            self.kw = kw

    final = NS(engine="faster_whisper", model="m", device="cpu", options={})
    for f in (None, final):
        kw = stt.make_recorder(Settings.load(env={}), use_microphone=False, recorder_cls=Rec, final=f).kw
        assert kw["language"] == "bn" and kw["ensure_sentence_ends_with_period"] is False
        assert kw["beam_size"] == 5 and kw["batch_size"] == 16


def test_window_log_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_fixes, "WINDOWS_LOG", tmp_path / "logs" / "stt_windows.jsonl")
    assert whisper_fixes.read_windows_since(0) == []
    w = whisper_fixes.Window(0, 2 * SR)
    whisper_fixes._log(np.zeros(2 * SR, dtype=np.float32), [w], 0, [seg(30)], [], 440)
    recs = whisper_fixes.read_windows_since(0)
    assert len(recs) == 1 and recs[0]["audio_s"] == 2.0 and recs[0]["windows"][0]["tokens"] == 30
    assert {"ts", "window_s", "token_cap", "forced_splits", "retries"} <= recs[0].keys()
    assert whisper_fixes.read_windows_since(recs[0]["ts"] + 1) == []
    json.loads(whisper_fixes.WINDOWS_LOG.read_text(encoding="utf-8").splitlines()[0])
