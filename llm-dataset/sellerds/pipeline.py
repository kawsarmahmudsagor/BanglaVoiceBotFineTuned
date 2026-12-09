"""Read -> split -> annotate (+retry) -> normalize -> validate + judge -> customer details -> augment -> write."""
from __future__ import annotations

import collections
import hashlib
import json
import random
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .annotate import Chat, annotate, judge
from .augment import augment
from .customer import add_customer_details
from .model import Conversation
from .normalize import normalize
from .prompt import ANNOTATE_PROMPT, JUDGE_PROMPT, SYSTEM_PROMPT, STYLE_PROMPT
from .render import review_md, row, style_row
from .source import read_all
from .split import assign_splits
from .tools import TOOLS
from .validate import validate


@dataclass
class Options:
    seed: int = 20261209
    copies: int = 2
    retries: int = 2
    use_judge: bool = True
    limit: int | None = None
    only: list[str] = field(default_factory=list)
    model: str = "gemma4:26b"


def process(conv: Conversation, chat: Chat, opts: Options, log) -> tuple[Conversation | None, list[str], int]:
    """(annotated conversation or None, last problems, attempts)."""
    feedback: list[str] | None = None
    problems: list[str] = []
    for attempt in range(1, opts.retries + 2):
        try:
            ann = normalize(annotate(conv, chat, feedback))
        except ValueError as e:
            problems = [str(e)]
            feedback = problems
            log({"id": conv.id, "attempt": attempt, "problems": problems})
            continue
        problems = validate(ann)
        if not problems and opts.use_judge:
            problems = judge(ann, chat)
        log({"id": conv.id, "attempt": attempt, "problems": problems})
        if not problems:
            return ann, [], attempt
        feedback = problems
    return None, problems, opts.retries + 1


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build(src: Path, out: Path, chat: Chat, opts: Options) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    convs = read_all(src)
    splits = assign_splits(convs, seed=opts.seed)
    todo = convs
    if opts.only:
        todo = [c for c in convs if c.id in set(opts.only)]
    elif opts.limit:
        todo = sorted(random.Random(opts.seed + 1).sample(convs, min(opts.limit, len(convs))), key=lambda c: c.id)
    rng = random.Random(opts.seed)
    stats = collections.Counter()
    tool_counts = collections.Counter()
    rows, style_rows, rejected, reviews = [], [], [], []
    logf = (out / "annotation_log.jsonl").open("w", encoding="utf-8")
    log = lambda rec: logf.write(json.dumps(rec, ensure_ascii=False) + "\n") or logf.flush()
    t0 = time.time()
    for n, conv in enumerate(todo, 1):
        split = splits[conv.id]
        ann, problems, attempts = process(conv, chat, opts, log)
        stats[f"attempts_{attempts}"] += 1
        if ann is None:
            rejected.append({"id": conv.id, "split": split, "problems": problems})
            stats["rejected"] += 1
            print(f"[{n}/{len(todo)}] {conv.id}: REJECTED ({len(problems)} problems)", flush=True)
            continue
        ann, inserted = add_customer_details(ann, rng)
        stats["customer_details_inserted"] += inserted
        final_problems = validate(ann, customer_filled=True)
        if final_problems:
            rejected.append({"id": conv.id, "split": split, "problems": final_problems})
            stats["rejected"] += 1
            continue
        for t in ann.turns:
            tool_counts.update(c.name for c in t.calls)
        rows.append(row(ann, split, conv.id, 0))
        style_rows.append(style_row(conv, split))
        if len(reviews) < 30:
            reviews.append(review_md(ann, split))
        stats[f"conv_{split}"] += 1
        if split == "train":
            for k in range(1, opts.copies + 1):
                aug = augment(ann, rng, k)
                if validate(aug, customer_filled=True):
                    stats["augment_dropped"] += 1
                    continue
                rows.append(row(aug, split, conv.id, k))
                stats["augment_rows"] += 1
                if k == 1 and len(reviews) < 30 and stats["augment_rows"] <= 3:
                    reviews.append(review_md(aug, split + ", augmented copy"))
        print(f"[{n}/{len(todo)}] {conv.id}: ok ({attempts} attempt(s)) {time.time() - t0:.0f}s", flush=True)
    logf.close()

    def dump(name, items):
        with (out / name).open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    dump("data.jsonl", rows)
    dump("style_only.jsonl", style_rows)
    dump("rejected.jsonl", rejected)
    (out / "review.md").write_text("# Review sample\n\n" + "\n\n---\n\n".join(reviews), encoding="utf-8")
    (out / "annotate_prompt.txt").write_text(ANNOTATE_PROMPT + "\n\n=== JUDGE ===\n\n" + JUDGE_PROMPT, encoding="utf-8")
    (out / "system_prompt.txt").write_text(SYSTEM_PROMPT + "\n\n=== STYLE-ONLY (experiment A) ===\n\n" + STYLE_PROMPT, encoding="utf-8")
    (out / "tools_v1.json").write_text(json.dumps(TOOLS, ensure_ascii=False, indent=1), encoding="utf-8")
    split_rows = collections.Counter(r["split"] for r in rows)
    summary = {
        "source_conversations": len(convs), "processed": len(todo), "rejected": stats["rejected"],
        "kept": {k.removeprefix("conv_"): v for k, v in stats.items() if k.startswith("conv_")},
        "rows_per_split": dict(split_rows), "augment_rows": stats["augment_rows"],
        "augment_dropped": stats["augment_dropped"], "customer_details_inserted": stats["customer_details_inserted"],
        "attempts": {k: v for k, v in stats.items() if k.startswith("attempts_")},
        "tool_calls": dict(tool_counts.most_common()), "split_sizes_all_500": dict(collections.Counter(splits.values())),
        "model": opts.model, "judge": opts.use_judge, "seed": opts.seed, "copies": opts.copies,
        "prompt_sha256": hashlib.sha256((ANNOTATE_PROMPT + JUDGE_PROMPT).encode()).hexdigest()[:12],
        "code_commit": _git_commit(), "seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary
