"""Pins and paths (no download, no fish-speech checkout needed)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PINNED = "66b1128c286c28c6b85e902a05dceb43792dd758"


def test_code_revision_is_upstream_commit_line_1():
    from mlops_backend import code

    line1 = (ROOT / "UPSTREAM_COMMIT").read_text(encoding="utf-8").splitlines()[0].strip()
    assert re.fullmatch(r"[0-9a-f]{40}", line1)
    assert code.CODE_REVISION == line1 == PINNED
    assert code.CODE_REPO == "https://github.com/fishaudio/fish-speech"


def test_base_pins():
    from mlops_backend import code

    assert code.BASE_REPO == "fishaudio/s2-pro"
    assert re.fullmatch(r"[0-9a-f]{40}", code.BASE_REVISION)
    assert "codec.pth" in code.MODEL_FILES and "config.json" in code.MODEL_FILES
    assert not any(f.endswith(".safetensors") for f in code.MODEL_FILES)


def test_upstream_dir_honours_env(tmp_path, monkeypatch):
    from mlops_backend import code

    (tmp_path / "fish_speech").mkdir()
    monkeypatch.setenv("FISH_SPEECH_DIR", str(tmp_path))
    assert code.upstream_dir() == tmp_path


def test_upstream_dir_without_fish_speech_is_clear(tmp_path, monkeypatch):
    from mlops_backend import code

    monkeypatch.setenv("FISH_SPEECH_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"fish-speech not found at .*; run scripts/setup_venvs.sh"):
        code.upstream_dir()


def test_upstream_dir_default_is_backend_dir(monkeypatch):
    from mlops_backend import code

    monkeypatch.delenv("FISH_SPEECH_DIR", raising=False)
    try:
        d = code.upstream_dir()
    except FileNotFoundError as e:
        assert str(ROOT / ".upstream") in str(e)
    else:
        assert d == ROOT / ".upstream"


def _local_base(d: Path) -> Path:
    from mlops_backend import code

    d.mkdir(parents=True)
    for name in (*code.MODEL_FILES, "model.safetensors.index.json"):
        (d / name).write_text("x")
    return d


def test_base_dir_honours_fish_base_dir_without_download(monkeypatch, tmp_path):
    from mlops_backend import code

    local = _local_base(tmp_path / "s2-pro")
    monkeypatch.setenv("FISH_BASE_DIR", str(local))
    try:
        import huggingface_hub
    except ImportError:
        pass
    else:
        monkeypatch.setattr(huggingface_hub, "snapshot_download",
                            lambda *a, **k: pytest.fail("snapshot_download called despite FISH_BASE_DIR"))
    assert code.base_dir() == local


def test_fish_base_dir_missing_files_is_clear(monkeypatch, tmp_path):
    from mlops_backend import code

    local = _local_base(tmp_path / "s2-pro")
    (local / "codec.pth").unlink()
    monkeypatch.setenv("FISH_BASE_DIR", str(local))
    with pytest.raises(FileNotFoundError, match=r"FISH_BASE_DIR .* is missing codec.pth"):
        code.base_dir()


def test_base_dir_asks_for_pinned_snapshot(monkeypatch, tmp_path):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from mlops_backend import code

    monkeypatch.delenv("FISH_BASE_DIR", raising=False)
    seen = {}

    def fake(repo, **kw):
        seen.update(kw, repo=repo)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    assert code.base_dir() == tmp_path
    assert seen["repo"] == "fishaudio/s2-pro" and seen["revision"] == code.BASE_REVISION
