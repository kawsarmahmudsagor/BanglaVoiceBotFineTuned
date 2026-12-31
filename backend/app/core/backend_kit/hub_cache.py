"""Model files already on this machine, so a run does not wait for Hugging Face (huggingface_hub imported lazily)."""
from __future__ import annotations

from pathlib import Path


def cached_snapshot(repo: str, required: list[str], revision: str | None = None) -> Path | None:
    """The repo's downloaded snapshot, found without any network request, or None when a `required` file (name or glob)
    is missing. Looks in the default hub cache ($HF_HOME/hub), then in the user's own (~/.cache/huggingface/hub), which
    the playground and manual downloads fill. The hub returns a half-downloaded snapshot too: hence `required`.
    A cached model is not updated; delete it from the cache to fetch a newer version."""
    from huggingface_hub import snapshot_download

    for where in ({}, {"cache_dir": str(Path.home() / ".cache" / "huggingface" / "hub")}):
        try:
            snap = Path(snapshot_download(repo, revision=revision, local_files_only=True, **where))
        except (OSError, ValueError):  # LocalEntryNotFoundError is one or both, by version
            continue
        if all(any(f.is_file() for f in snap.glob(p)) for p in required):
            print(f"{repo}: using the copy in {snap}", flush=True)
            return snap
    return None
