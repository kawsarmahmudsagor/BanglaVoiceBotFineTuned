"""sellerds build --src <xlsx dir> --out <dir> [--limit 20] [--only ID ...]"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from . import apni
from .annotate import Ollama
from .pipeline import Options, build, reprompt, restage_dir


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _save(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")


def add_apni(a: argparse.Namespace) -> dict:
    rows = _rows(a.src)
    twins = _rows(a.also) if a.also else []
    if twins and [len(apni.user_turns(r["messages"])) for r in twins] != [len(apni.user_turns(r["messages"])) for r in rows]:
        raise SystemExit("--also does not hold the same conversations in the same order")
    added, writer = apni.extend(rows, Ollama(host=a.host, model=a.model, temperature=1.0, num_ctx=8192), a.share, a.seed)
    new = [apni.new_row(rows[i], job, ex) for i, job, ex in added]
    _save(a.out / "data.jsonl", rows + new)
    _save(a.out / "address_form_only.jsonl", new)
    _save(a.out / "address_form_rejected.jsonl", writer.rejected)
    if twins:
        # The same customer message by number: only tool steps lie between them, never at the place itself.
        _save(a.also_out / "data.jsonl", twins + [apni.new_row(twins[i], job, ex) for i, job, ex in added])
    summary = {"rows": len(rows) + len(new), "added": len(new), "rejected_tries": len(writer.rejected),
               "kinds": dict(Counter(job.kind for _, job, _ in added)),
               "added_per_split": dict(Counter(apni.split_of(r) for r in new)),
               "distinct_replies": len({e["assistant"] for _, _, ex in added for e in ex}),
               "share": a.share, "seed": a.seed, "model": a.model, "source": str(a.src)}
    (a.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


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
    rp = sub.add_parser("reprompt", help="rewrite the system message of built rows with the current prompts")
    rp.add_argument("--dir", type=Path, required=True)
    rs = sub.add_parser("restage", help="copy a built dir, putting dependent tool calls in later steps")
    rs.add_argument("--src", type=Path, required=True)
    rs.add_argument("--out", type=Path, required=True)
    ap = sub.add_parser("apni", help="add rows where the customer asks for তুমি and the assistant keeps আপনি")
    ap.add_argument("--src", type=Path, required=True, help="data.jsonl of a chat dataset")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--also", type=Path, help="the same conversations with tool calls: gets the same exchanges, into --also-out")
    ap.add_argument("--also-out", type=Path)
    ap.add_argument("--share", type=float, default=0.05, help="new rows per existing row, in every split")
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--model", default="gemma4:26b")
    a = p.parse_args(argv)
    if a.cmd == "apni":
        print(json.dumps(add_apni(a), ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "restage":
        print(json.dumps(restage_dir(a.src, a.out)))
        return 0
    if a.cmd == "reprompt":
        print(json.dumps(reprompt(a.dir)))
        return 0
    opts = Options(seed=a.seed, copies=a.copies, retries=a.retries, use_judge=not a.no_judge, limit=a.limit,
                   only=a.only, model=a.model, commit=a.commit)
    summary = build(a.src, a.out, Ollama(host=a.host, model=a.model), opts)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
