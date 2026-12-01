"""VM install check: `python -m mlops_backend.check`. Exits 1 if CUDA or an import is missing."""
from __future__ import annotations

import sys
from importlib import import_module, metadata

_DIST = {"perth": "resemble-perth"}  # import name -> distribution name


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
    for mod in ["transformers", "peft", "librosa", "s3tokenizer", "perth"]:
        try:
            import_module(mod)
            print(f"{mod} {metadata.version(_DIST.get(mod, mod))}")
        except Exception as e:  # noqa: BLE001
            print(f"{mod} import failed: {type(e).__name__}: {e}", file=sys.stderr)
            ok = False
    # the kit modules train/eval import, so a missing upstream dependency shows here, not mid-run
    try:
        from .code import import_kit

        import_kit()
        print("kit OK")
    except Exception as e:  # noqa: BLE001
        print(f"kit import failed: {type(e).__name__}: {e}", file=sys.stderr)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
