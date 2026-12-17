"""VM install check: `python -m mlops_backend.check`. Exits 1 if CUDA, an import, the fish-speech commit or the
in-process patches fail."""
from __future__ import annotations

import os
import subprocess
import sys
from importlib import import_module, metadata
from pathlib import Path

_DIST = {"hydra": "hydra-core"}  # import name -> distribution name
_MODULES = ["lightning", "hydra", "omegaconf", "loralib", "transformers", "tiktoken", "safetensors", "torchaudio"]
# the upstream modules prepare/train import, so a missing upstream dependency shows here, not mid-run
_FISH_MODULES = ["fish_speech.models.text2semantic.llama", "fish_speech.models.text2semantic.lit_module",
                 "fish_speech.models.text2semantic.lora", "fish_speech.datasets.semantic", "fish_speech.tokenizer",
                 "fish_speech.scheduler"]
EXPECTED_TORCH = "2.8.0"


def upstream_revision(d: Path, run=subprocess.run) -> str | None:
    """HEAD of the fish-speech checkout at `d`, or None when it is not a git checkout."""
    try:
        res = run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    return res.stdout.strip() if res.returncode == 0 and res.stdout.strip() else None


def check_upstream(run=subprocess.run) -> tuple[bool, str]:
    from .code import CODE_REVISION, upstream_dir

    try:
        d = upstream_dir()
    except FileNotFoundError as e:
        return False, str(e)
    rev = upstream_revision(d, run)
    if rev != CODE_REVISION:
        return False, f"fish-speech at {d} is at {rev or 'unknown'}, expected {CODE_REVISION}; run scripts/setup_venvs.sh"
    return True, f"fish-speech {d} at {rev}"


def main() -> int:
    ok = True
    try:
        import torch

        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
        print(f"torch {torch.__version__} cuda {torch.cuda.is_available()} "
              f"capability {f'{cap[0]}.{cap[1]}' if cap else 'n/a'}")
        ok = torch.cuda.is_available()
    except Exception as e:  # noqa: BLE001
        print(f"torch import failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    if not torch.__version__.startswith(EXPECTED_TORCH):
        print(f"warning: expected torch {EXPECTED_TORCH}+cu128, got {torch.__version__}", file=sys.stderr)
    up_ok, msg = check_upstream()
    print(msg, file=sys.stdout if up_ok else sys.stderr)
    ok = ok and up_ok
    for mod in _MODULES:
        try:
            import_module(mod)
            print(f"{mod} {metadata.version(_DIST.get(mod, mod))}")
        except Exception as e:  # noqa: BLE001
            print(f"{mod} import failed: {type(e).__name__}: {e}", file=sys.stderr)
            ok = False
    if up_ok:
        from .code import upstream_dir

        if str(upstream_dir()) not in sys.path:
            sys.path.insert(0, str(upstream_dir()))
        for mod in _FISH_MODULES:
            try:
                import_module(mod)
                print(f"{mod} OK")
            except Exception as e:  # noqa: BLE001
                print(f"{mod} import failed: {type(e).__name__}: {e}", file=sys.stderr)
                ok = False
        try:
            from .patches import apply_patches

            apply_patches()
            print("patches OK (non-reentrant checkpoint, bf16 frozen weights, resumable LoRA checkpoints)")
        except Exception as e:  # noqa: BLE001
            print(f"apply_patches failed: {type(e).__name__}: {e}", file=sys.stderr)
            ok = False
    if os.environ.get("FISH_BASE_DIR"):
        try:
            from .code import base_dir

            print(f"base model {base_dir()} (FISH_BASE_DIR)")
        except Exception as e:  # noqa: BLE001
            print(f"base model: {e}", file=sys.stderr)
            ok = False
    else:
        print("base model: HF cache (downloaded at the first prepare; the repo is gated) or set FISH_BASE_DIR")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
