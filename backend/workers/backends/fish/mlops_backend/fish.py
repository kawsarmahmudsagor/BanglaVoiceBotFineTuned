"""Fish family handlers. The phase handlers (prepare, train, eval, export) are re-exported here as they are added;
torch, lightning and fish_speech are imported inside functions only."""
from __future__ import annotations

from pathlib import Path

from app.core.backend_kit import max_skip_share
from app.core.contract import RunConfig, RunDir, write_prepared_refs
from app.core.prepare import ensure_prepared

from .code import base_dir, upstream_dir
from .prepare import fish as _prep


def check_fish_files(info) -> None:
    """Cache-hit safety: every split of the prepared dir must still have at least one protos file."""
    for split in info.counts:
        d = Path(info.path) / split / "protos"
        if not any(d.glob("*.protos")):
            raise RuntimeError(f"prepared cache {info.path} is missing {d}/*.protos; delete the cache and re-run prepare")


def prepare_fish(rd: RunDir, cfg: RunConfig, rep) -> int:
    codec = base_dir() / "codec.pth"
    upstream = upstream_dir()
    spec = _prep.fish_spec(cfg)
    opts = _prep.prep_opts(cfg)
    share = max_skip_share(cfg)
    refs = []
    for role, key, splits in (("train", "train", ["train", "val"]), ("eval", "eval", None)):
        ds = cfg.datasets.get(key)
        if ds is None:
            continue
        build = _prep.build_fish(codec, rep, upstream=upstream, probe=lambda p: _prep.probe_duration(p), **opts)
        pi = ensure_prepared(cfg, ds, spec, build, splits=splits, max_skip_share=share)
        check_fish_files(pi)
        refs.append({"role": role, **pi.model_dump()})
    write_prepared_refs(rd, refs)
    return 0


prepare = prepare_fish  # phase handler looked up by phases._dispatch

from .train import train_fish as train  # noqa: E402,F401 - phase handler looked up by phases._dispatch
from .eval import eval_fish as eval  # noqa: E402,A001,F401  (phase handler names looked up by phases._dispatch)
from .export import export_fish as export  # noqa: E402,F401
