"""cached_snapshot against a real cache layout; every network call would raise."""
from pathlib import Path

import pytest

hub = pytest.importorskip("huggingface_hub")

from app.core.backend_kit.hub_cache import cached_snapshot  # noqa: E402

SHA = "a" * 40


def _snap(root: Path, *files: str, sha: str = SHA) -> Path:
    repo = root / "models--a--b"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(sha)
    snap = repo / "snapshots" / sha
    for f in files:
        (snap / f).parent.mkdir(parents=True, exist_ok=True)
        (snap / f).write_text("x")
    return snap


@pytest.fixture
def caches(monkeypatch, tmp_path):
    """(platform cache, user cache)"""
    real = hub.snapshot_download
    platform, home = tmp_path / "hf" / "hub", tmp_path / "home"

    def local_only(repo, **kw):
        assert kw["local_files_only"] is True
        return real(repo, **{"cache_dir": str(platform), **kw})

    monkeypatch.setattr(hub, "snapshot_download", local_only)
    monkeypatch.setattr(Path, "home", lambda: home)
    return platform, home / ".cache" / "huggingface" / "hub"


def test_a_complete_snapshot_is_used(caches):
    snap = _snap(caches[0], "llm.pt", "tok/vocab.json")
    assert cached_snapshot("a/b", ["llm.pt", "tok/*.json"]) == snap


def test_the_users_own_cache_is_used_when_the_platform_has_none(caches):
    snap = _snap(caches[1], "llm.pt")
    assert cached_snapshot("a/b", ["llm.pt"]) == snap


def test_a_half_downloaded_snapshot_is_passed_over(caches):
    _snap(caches[0], "llm.pt")
    assert cached_snapshot("a/b", ["llm.pt", "flow.pt"]) is None
    full = _snap(caches[1], "llm.pt", "flow.pt")
    assert cached_snapshot("a/b", ["llm.pt", "flow.pt"]) == full


def test_nothing_cached_and_another_revision(caches):
    assert cached_snapshot("a/b", ["llm.pt"]) is None
    snap = _snap(caches[0], "llm.pt")
    assert cached_snapshot("a/b", ["llm.pt"], revision=SHA) == snap
    assert cached_snapshot("a/b", ["llm.pt"], revision="b" * 40) is None
