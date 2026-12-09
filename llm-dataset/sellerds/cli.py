"""sellerds build --src <xlsx dir> --out <dir> [--limit 20] [--only ID ...]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .annotate import Ollama
from .pipeline import Options, build


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sellerds")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="annotate, validate, augment and write the dataset")
    b.add_argument("--src", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--limit", type=int)
    b.add_argument("--only", nargs="*", default=[])
    b.add_argument("--seed", type=int, default=20261209)
    b.add_argument("--copies", type=int, default=2)
    b.add_argument("--retries", type=int, default=2)
    b.add_argument("--no-judge", action="store_true")
    b.add_argument("--host", default="http://localhost:11434")
    b.add_argument("--model", default="gemma4:26b")
    b.add_argument("--commit", help="code commit to record (when running from a copy without .git)")
    a = p.parse_args(argv)
    opts = Options(seed=a.seed, copies=a.copies, retries=a.retries, use_judge=not a.no_judge, limit=a.limit,
                   only=a.only, model=a.model, commit=a.commit)
    summary = build(a.src, a.out, Ollama(host=a.host, model=a.model), opts)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
