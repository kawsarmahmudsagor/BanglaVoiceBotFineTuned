"""Install check helpers (no torch, git or fish-speech needed)."""
import types

from mlops_backend import check
from mlops_backend.code import CODE_REVISION


def _git(stdout, code=0, seen=None):
    def run(argv, **kw):
        if seen is not None:
            seen.append(argv)
        return types.SimpleNamespace(returncode=code, stdout=stdout)

    return run


def test_upstream_revision(tmp_path):
    seen = []
    assert check.upstream_revision(tmp_path, _git("abc\n", seen=seen)) == "abc"
    assert seen == [["git", "-C", str(tmp_path), "rev-parse", "HEAD"]]
    assert check.upstream_revision(tmp_path, _git("", code=128)) is None


def test_check_upstream_commit(tmp_path, monkeypatch):
    (tmp_path / "fish_speech").mkdir()
    monkeypatch.setenv("FISH_SPEECH_DIR", str(tmp_path))
    ok, msg = check.check_upstream(_git(CODE_REVISION + "\n"))
    assert ok and CODE_REVISION in msg
    ok, msg = check.check_upstream(_git("deadbeef\n"))
    assert not ok and "deadbeef" in msg and CODE_REVISION in msg


def test_check_upstream_missing_checkout(tmp_path, monkeypatch):
    monkeypatch.setenv("FISH_SPEECH_DIR", str(tmp_path))
    ok, msg = check.check_upstream(_git(CODE_REVISION))
    assert not ok and "run scripts/setup_venvs.sh" in msg
