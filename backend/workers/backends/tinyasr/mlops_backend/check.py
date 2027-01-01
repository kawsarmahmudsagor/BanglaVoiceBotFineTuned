"""VM install check: `python -m mlops_backend.check`. Exits 1 if CUDA, an import or the native library is missing."""
from __future__ import annotations

import sys
from importlib import metadata


def main() -> int:
    ok = True
    try:
        import torch

        print(f"torch {torch.__version__} cuda {torch.cuda.is_available()}")
        ok = torch.cuda.is_available()
        import k2

        print(f"k2 {metadata.version('k2')} graph on GPU {k2.ctc_graph([[1, 2]], device='cuda').shape}")
        from .trainer import ICEFALL

        sys.path.insert(0, str(ICEFALL))
        import icefall.checkpoint  # noqa: F401
        import icefall.utils  # noqa: F401

        print(f"icefall {ICEFALL}")
    except Exception as e:  # noqa: BLE001
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        ok = False
    try:
        from .engine import library_path, load_library

        load_library()
        print(f"tinyasr library {library_path()}")
    except Exception as e:  # noqa: BLE001
        print(e, file=sys.stderr)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
