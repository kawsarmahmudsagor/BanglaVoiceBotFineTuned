import dataclasses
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
    # Merging 6.5-12 s into the first window would make it 12 s (> 10 s), and both gaps (0.5 s, 1 s) are longer than
    # GAP_SPLIT_S anyway: three windows.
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
    assert join_overlap("আমি আজ বাজারে গেলাম", "বাজারে গেলাম এবং ফিরলাম") == "আমি আজ বাজারে গেলাম এবং ফিরলাম"
    assert join_overlap("এক দুই", "তিন চার") == "এক দুই তিন চার"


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


def test_short_gap_merges_and_long_gap_splits():
    audio = np.zeros(7 * SR, dtype=np.float32)
    short = int(whisper_fixes.GAP_SPLIT_S * SR) // 2      # a gap below GAP_SPLIT_S: same window
    ws, _ = plan_windows(audio, [(0, 3 * SR), (3 * SR + short, 6 * SR)], 10.0)
    assert [(w.start, w.end) for w in ws] == [(0, 6 * SR)]
    long = int(whisper_fixes.GAP_SPLIT_S * SR) * 2        # above it: a new window although 10 s would fit
    ws, _ = plan_windows(audio, [(0, 3 * SR), (3 * SR + long, 6 * SR)], 10.0)
    assert [(w.start, w.end) for w in ws] == [(0, 3 * SR), (3 * SR + long, 6 * SR)]


# ---------- transcribe / _decode (P4-P6) with a fake faster-whisper ----------

@dataclasses.dataclass
class Seg:
    id: int
    start: float
    end: float
    text: str
    tokens: list
    compression_ratio: float


class FakeOrig:
    """BatchedInferencePipeline.transcribe stand-in: one Seg per clip. first(clip) / retry(clip) give (text, tokens,
    compression) for the first decode and for the P5 retry's sub-windows."""

    def __init__(self, first, retry=None):
        self.first, self.retry, self.calls = first, retry, []

    def __call__(self, pipeline, audio, **kw):
        self.calls.append({"audio_len": len(audio), **kw})
        if "clip_timestamps" not in kw:
            return "whole-turn", "info"
        make = self.first if len(self.calls) == 1 else self.retry
        segs = []
        for i, c in enumerate(kw["clip_timestamps"]):
            text, n, cr = make(i, c)
            segs.append(Seg(0, c["start"], c["end"], text, list(range(n)), cr))
        return iter(segs), "info"


PIPE = NS(model=NS(max_length=880))   # token cap 440
PARTS = ["one two", "three four", "five six", "seven eight", "nine ten"]   # no overlap between neighbours


@pytest.fixture
def windows_log(tmp_path, monkeypatch):
    monkeypatch.setattr(whisper_fixes, "WINDOWS_LOG", tmp_path / "w.jsonl")
    return tmp_path / "w.jsonl"


def regions(monkeypatch, rs):
    monkeypatch.setattr(whisper_fixes, "_speech_regions", lambda audio: rs)


def run(orig, seconds=8):
    segs, info = whisper_fixes.transcribe(orig, PIPE, np.zeros(seconds * SR, dtype=np.float32), {"beam_size": 5})
    return list(segs), info


def test_low_rate_window_retried_and_kept_with_more_tokens(monkeypatch, windows_log):
    regions(monkeypatch, [(0, 8 * SR)])
    orig = FakeOrig(lambda i, c: ("short", 20, 1.2), lambda i, c: (PARTS[i], 60, 1.5))   # 20 tok / 8 s: low rate
    segs, _ = run(orig)
    assert len(orig.calls) == 2 and all(c["end"] - c["start"] <= 5.0 for c in orig.calls[1]["clip_timestamps"])
    n = len(orig.calls[1]["clip_timestamps"])   # 5 s sub-windows of unbroken speech (forced splits)
    assert n >= 2 and [s.text for s in segs] == [" " + " ".join(PARTS[:n])] and len(segs[0].tokens) == 60 * n
    rec = json.loads(windows_log.read_text(encoding="utf-8"))          # P6: one log line per decode
    assert rec["retries"] == [{"window": 0, "reason": "low_rate", "old_tokens": 20, "new_tokens": 60 * n,
                               "sub_windows": n, "kept": True}]
    assert rec["token_cap"] == 440 and rec["windows"][0]["tokens"] == 60 * n


def test_retry_dropped_when_it_loops(monkeypatch, windows_log):
    regions(monkeypatch, [(0, 8 * SR)])
    orig = FakeOrig(lambda i, c: ("short", 20, 1.2), lambda i, c: ("again again", 90, 2.5))   # compression > 2.4
    segs, _ = run(orig)
    assert [s.text for s in segs] == [" short"]
    assert json.loads(windows_log.read_text(encoding="utf-8"))["retries"][0]["kept"] is False


def test_retry_dropped_without_more_tokens(monkeypatch, windows_log):
    regions(monkeypatch, [(0, 8 * SR)])
    orig = FakeOrig(lambda i, c: ("short", 438, 1.2), lambda i, c: ("less", 100, 1.0))   # 438 tokens: hit the cap
    segs, _ = run(orig)
    retry = json.loads(windows_log.read_text(encoding="utf-8"))["retries"][0]
    assert [s.text for s in segs] == [" short"] and retry["reason"] == "token_cap" and retry["kept"] is False


def test_no_speech_windows_fall_back_to_the_stock_pipeline(monkeypatch, windows_log):
    regions(monkeypatch, [])
    orig = FakeOrig(None)
    assert whisper_fixes.transcribe(orig, PIPE, np.zeros(SR, dtype=np.float32), {"vad_filter": True, "beam_size": 5}) == ("whole-turn", "info")
    assert orig.calls == [{"audio_len": SR, "vad_filter": True, "beam_size": 5}] and not windows_log.exists()


def test_overlapping_windows_pad_the_audio(monkeypatch, windows_log):
    rng = np.random.default_rng(0)
    audio = rng.normal(size=14 * SR).astype(np.float32)
    regions(monkeypatch, [(0, 14 * SR)])                      # unbroken: a forced split with 1 s overlap
    orig = FakeOrig(lambda i, c: (["alpha", "zulu"][i], 200, 1.2))   # enough tokens: no retry
    segs, _ = whisper_fixes.transcribe(orig, PIPE, audio, {})
    segs = list(segs)
    clips = orig.calls[0]["clip_timestamps"]
    total = round(sum(c["end"] - c["start"] for c in clips) * SR)
    assert len(clips) == 2 and total > len(audio)
    assert orig.calls[0]["audio_len"] == total + 1 and orig.calls[0]["vad_filter"] is False
    assert [s.text for s in segs] == [" alpha", " zulu"] and [s.id for s in segs] == [1, 2]


def test_a_path_is_decoded_with_faster_whisper_audio(monkeypatch, windows_log, tmp_path):
    decoded = []
    audio_mod = types.ModuleType("faster_whisper.audio")
    audio_mod.decode_audio = lambda path, sampling_rate: decoded.append((path, sampling_rate)) or np.zeros(SR, np.float32)
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", audio_mod)
    regions(monkeypatch, [])
    assert whisper_fixes.transcribe(FakeOrig(None), PIPE, str(tmp_path / "a.wav"), {}) == ("whole-turn", "info")
    assert decoded == [(str(tmp_path / "a.wav"), SR)]


def test_real_decode_audio_reads_a_wav_path(tmp_path):
    """faster-whisper 1.2.1 opens files with av.open(..., metadata_errors="ignore"); PyAV 19 rejects that keyword,
    so pyproject pins av<19. This reads a real WAV through the installed faster-whisper and PyAV (no model, no GPU)."""
    import wave
    fw_audio = pytest.importorskip("faster_whisper.audio")
    p = tmp_path / "a.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(b"\x00\x10" * SR)
    assert len(fw_audio.decode_audio(str(p), sampling_rate=SR)) == SR


# ---------- install / torch first ----------

def test_install_failure_is_logged_in_the_server_process(caplog):
    def broken():
        raise ImportError("libctranslate2.so: cannot open shared object file")
    with caplog.at_level("WARNING", logger="voicebot.stt"):
        assert stt.install_whisper_fixes(broken, is_parent=lambda: True) is False
    assert "faster-whisper could not be imported" in caplog.text and "libctranslate2" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="voicebot.stt"):
        assert stt.install_whisper_fixes(broken, is_parent=lambda: False) is False   # a spawned STT child
    assert not caplog.records
    assert stt.install_whisper_fixes(lambda: None, is_parent=lambda: True) is True


def test_load_torch_first_only_on_linux():
    seen = []
    assert whisper_fixes.load_torch_first("win32", import_module=seen.append) is False and seen == []
    assert whisper_fixes.load_torch_first("linux", import_module=seen.append) is True and seen == ["torch"]
    def missing(name): raise ImportError(name)
    assert whisper_fixes.load_torch_first("linux", import_module=missing) is False


def test_importing_stt_imports_torch_before_faster_whisper(tmp_path):
    """On Linux, voicebot.stt imports torch before faster_whisper (the venv's cuBLAS, not the system one). Run in a
    child interpreter with fake torch / faster_whisper modules that record the import order."""
    import os
    import subprocess
    fakes = tmp_path / "fakes"
    fakes.mkdir()
    (fakes / "torch.py").write_text("import builtins\nbuiltins.ORDER.append('torch')\n")
    (fakes / "faster_whisper.py").write_text(
        "import builtins\nbuiltins.ORDER.append('faster_whisper')\n"
        "class WhisperModel:\n    def __init__(self, *a, **k): pass\n"
        "class BatchedInferencePipeline:\n    def transcribe(self, audio, **k): return None\n")
    # numpy and dotenv are imported before sys.platform is faked: numpy's own import checks the real platform
    code = ("import builtins, sys, numpy, dotenv\nbuiltins.ORDER = []\nsys.platform = 'linux'\n"
            "import voicebot.stt\nprint(','.join(builtins.ORDER))\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(fakes), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "torch,faster_whisper"
