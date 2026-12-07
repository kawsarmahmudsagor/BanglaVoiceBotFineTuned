import pytest

from worker_f5 import resolve_f5


def test_export_dir(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / "vocab.txt").write_text("a\n", encoding="utf-8")
    assert resolve_f5(str(tmp_path)) == (str(tmp_path / "model.safetensors"), str(tmp_path / "vocab.txt"))


def test_final_dir(tmp_path):
    (tmp_path / "model_last.pt").write_bytes(b"x")
    (tmp_path / "vocab.txt").write_text("a\n", encoding="utf-8")
    assert resolve_f5(str(tmp_path)) == (str(tmp_path / "model_last.pt"), str(tmp_path / "vocab.txt"))


def test_export_wins_over_pt(tmp_path):
    for name in ("model.safetensors", "model_last.pt", "vocab.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert resolve_f5(str(tmp_path))[0].endswith("model.safetensors")


def test_missing_path_is_hub_id(tmp_path):
    assert resolve_f5(str(tmp_path / "nope")) is None
    assert resolve_f5("ai4bharat/IndicF5") is None


def test_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError) as exc:
        resolve_f5(str(tmp_path))
    assert str(exc.value) == (
        f"no F5 weights (model.safetensors or model_last.pt) with vocab.txt in {tmp_path}")


def test_weights_without_vocab_raises(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError):
        resolve_f5(str(tmp_path))


def test_speak_paced_emits_each_clause_then_its_pause():
    import numpy as np
    from pacing import COMMA_PAUSE_S, END_PAUSE_S
    from worker_f5 import speak_paced

    said, chunks = [], []

    def synth_one(text):
        said.append(text)
        return np.ones(100, dtype=np.float32)

    speak_paced("আপনি কেমন আছেন, আমি ভালো আছি।", synth_one, 1000, chunks.append)
    assert said == ["আপনি কেমন আছেন,", "আমি ভালো আছি।"]
    assert [len(c) for c in chunks] == [100 + int(COMMA_PAUSE_S * 1000), 100 + int(END_PAUSE_S * 1000)]
    assert all(c.dtype == np.float32 for c in chunks)
    assert not chunks[0][100:].any() and chunks[0][:100].all()


def test_speak_paced_blank_text_emits_nothing():
    from worker_f5 import speak_paced

    chunks = []
    speak_paced("   ", lambda t: None, 1000, chunks.append)
    assert chunks == []
