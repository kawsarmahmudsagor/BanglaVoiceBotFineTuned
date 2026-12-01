"""code_dir() asks the hub for every kit source file (no download here)."""
from fnmatch import fnmatch

import pytest


def test_code_dir_patterns_cover_src_root_and_nested(monkeypatch, tmp_path):
    huggingface_hub = pytest.importorskip("huggingface_hub")

    import mlops_backend.code as code

    seen = {}

    def fake(repo, **kw):
        seen.update(kw)
        return str(tmp_path)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    code.code_dir()
    for f in ("chatterbox-finetuning/src/config.py", "chatterbox-finetuning/src/chatterbox_/tts.py"):
        assert any(fnmatch(f, p) for p in seen["allow_patterns"]), f
