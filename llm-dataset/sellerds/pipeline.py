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

from .annotate import Chat, annotate, drop_turns, judge, off_topic
from .augment import augment, has_concession
from .customer import add_customer_details, reroll_customer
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
    commit: str | None = None
    drop_unsupported: bool = True


def process(conv: Conversation, chat: Chat, opts: Options, log) -> tuple[Conversation | None, list[str], int, Conversation | None]:
    """(annotated conversation or None, problems of the best attempt, attempts, best attempt). Retries are repairs:
    the best attempt so far and its problems go back to the annotator."""
    best: tuple[int, Conversation | None, list[str]] = (10**9, None, [])
    for attempt in range(1, opts.retries + 2):
        prev, prev_problems = best[1], best[2]
        try:
            ann = normalize(annotate(conv, chat, prev_problems or None, prev))
        except (ValueError, RuntimeError) as e:
            log({"id": conv.id, "attempt": attempt, "problems": [str(e)]})
            if best[1] is None:
                best = (10**9, None, [str(e)])
            continue
        problems = validate(ann)
        if not problems and opts.use_judge:
            problems = judge(ann, chat)
        log({"id": conv.id, "attempt": attempt, "problems": problems})
        if not problems:
            return ann, [], attempt, ann
        if len(problems) <= best[0]:
            best = (len(problems), ann, problems)
    return None, best[2], opts.retries + 1, best[1]


JUDGE_PREFIX = "fact not supported by any tool result"


def salvage(best: Conversation, problems: list[str]) -> Conversation | None:
    """When the only problems left are judge findings on exchanges without tool calls, drop those exchanges."""
    idx = []
    for p in problems:
        if JUDGE_PREFIX not in p or not p.startswith("turn "):
            return None
        try:
            i = int(p.split()[1].rstrip(":"))
        except ValueError:
            return None
        if not (0 <= i < len(best.turns)) or best.turns[i].calls:
            return None
        idx.append(i)
    fixed = drop_turns(best, idx)
    return fixed if not validate(fixed) else None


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
        bad = off_topic(conv, chat) if opts.use_judge else []
        if bad:
            stats["off_topic_turns_dropped"] += len(bad)
            stats["conversations_with_off_topic"] += 1
            log({"id": conv.id, "off_topic_dropped": [(i, conv.turns[i].buyer, conv.turns[i].seller) for i in bad]})
            conv = drop_turns(conv, bad)
        ann, problems, attempts, best = process(conv, chat, opts, log)
        stats[f"attempts_{attempts}"] += 1
        if ann is None and best is not None and opts.drop_unsupported:
            ann = salvage(best, problems)
            if ann is not None:
                stats["salvaged_conversations"] += 1
                stats["salvaged_turns_dropped"] += len(best.turns) - len(ann.turns)
                log({"id": conv.id, "salvaged_by_dropping": problems})
        if ann is None:
            rejected.append({"id": conv.id, "split": split, "problems": problems,
                             "best_attempt": review_md(best, split) if best is not None else None})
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
            concession = has_concession(ann)
            stats["conversations_with_discount"] += concession
            for k in range(1, opts.copies + 1):
                decline = concession and k == opts.copies  # last copy: the shop has no offer
                aug = reroll_customer(augment(ann, rng, k, decline=decline), rng)
                stats["decline_copies"] += decline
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
        "off_topic_turns_dropped": stats["off_topic_turns_dropped"],
        "conversations_with_off_topic": stats["conversations_with_off_topic"],
        "conversations_with_discount": stats["conversations_with_discount"], "decline_copies": stats["decline_copies"],
        "tool_calls": dict(tool_counts.most_common()), "split_sizes_all_500": dict(collections.Counter(splits.values())),
        "model": opts.model, "judge": opts.use_judge, "seed": opts.seed, "copies": opts.copies,
        "prompt_sha256": hashlib.sha256((ANNOTATE_PROMPT + JUDGE_PROMPT).encode()).hexdigest()[:12],
        "code_commit": opts.commit or _git_commit(),
        "salvaged_conversations": stats["salvaged_conversations"], "salvaged_turns_dropped": stats["salvaged_turns_dropped"], "seconds": round(time.time() - t0),
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


def reprompt(out: Path) -> dict:
    """Replace the system message in data.jsonl (SYSTEM_PROMPT) and style_only.jsonl (STYLE_PROMPT) and rewrite
    system_prompt.txt. The annotation does not depend on the system prompt, so a prompt change needs no rebuild."""
    counts = {}
    for name, prompt in (("data.jsonl", SYSTEM_PROMPT), ("style_only.jsonl", STYLE_PROMPT)):
        p = out / name
        rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            if r["messages"] and r["messages"][0]["role"] == "system":
                r["messages"][0]["content"] = prompt
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        counts[name] = len(rows)
    (out / "system_prompt.txt").write_text(SYSTEM_PROMPT + "\n\n=== STYLE-ONLY (experiment A) ===\n\n" + STYLE_PROMPT, encoding="utf-8")
    return counts


def restage_dir(src: Path, out: Path) -> dict:
    """Copy a built dataset dir to `out` with data.jsonl re-split into dependent tool-call steps."""
    import shutil

    from .render import restage

    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != "data.jsonl":
            shutil.copy2(f, out / f.name)
    rows = [json.loads(l) for l in (src / "data.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    changed = 0
    for r in rows:
        new = restage(r["messages"])
        changed += new != r["messages"]
        r["messages"] = new
    (out / "data.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"rows": len(rows), "restaged": changed}
