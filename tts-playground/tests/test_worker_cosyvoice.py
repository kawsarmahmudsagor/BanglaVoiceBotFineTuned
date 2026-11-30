import pytest

from worker_cosyvoice import resolve_cosyvoice


def test_complete_dir(tmp_path):
    (tmp_path / "cosyvoice3.yaml").write_text("a: 1\n", encoding="utf-8")
    assert resolve_cosyvoice(str(tmp_path)) == str(tmp_path)


def test_dir_without_yaml_raises(tmp_path):
    with pytest.raises(ValueError) as exc:
        resolve_cosyvoice(str(tmp_path))
    assert str(exc.value) == f"not a complete CosyVoice model dir (no cosyvoice3.yaml): {tmp_path}"


def test_missing_path_is_hub_id(tmp_path):
    assert resolve_cosyvoice(str(tmp_path / "nope")) is None
    assert resolve_cosyvoice("kawshikbuet17/bengali-cosyvoice3-tts") is None
