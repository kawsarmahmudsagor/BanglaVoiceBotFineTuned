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
