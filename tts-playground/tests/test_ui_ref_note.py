import numpy as np
import pytest
import soundfile as sf

from registry import UPLOAD, Entry

ui = pytest.importorskip("tts_ui")


def _wav(path, seconds, sr=24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(seconds * sr), dtype="float32"), sr)
    return path


@pytest.fixture
def entries(tmp_path, monkeypatch):
    refs = tmp_path / "refs"
    _wav(refs / "Farhan.wav", 18.35)
    (refs / "Farhan.txt").write_text("বাক্য।", encoding="utf-8")
    es = [Entry("f5 run", "f5", "ckpt", refs, "r-1", "farhan"),
          Entry("cb run", "chatterbox", "ckpt", refs, "r-2", "farhan")]
    monkeypatch.setattr(ui, "_entries", es)
    return tmp_path


def test_ref_note_warns_for_long_f5_dataset_voice(entries):
    choice = "Dataset voice · Farhan (farhan, 18.4 s)"
    assert "18.4 s" in ui.ref_note("f5 run", choice, None)
    assert ui.ref_note("cb run", choice, None) == ""


def test_ref_note_checks_uploads(entries):
    long, short = _wav(entries / "u1.wav", 13.0), _wav(entries / "u2.wav", 8.0)
    assert "13.0 s" in ui.ref_note("f5 run", UPLOAD, str(long))
    assert ui.ref_note("f5 run", UPLOAD, str(short)) == ""
    assert ui.ref_note("f5 run", UPLOAD, None) == ""
    assert ui.ref_note(None, UPLOAD, str(long)) == ""
