"""Is the configured LLM's Bangla usable for the voice bot? Run on the VM with the backend from .env:

    python -m voicebot.bn.llm_check [--max-tokens N] [--vocab PATH] [--prompts PATH]

Sends each prompt of bench/llm_prompts_bn.txt (a line with " >> " is a conversation: every turn is sent with the
history before it, only the last reply is checked) through the backend and the system prompt in Settings. Per reply:
tokens (the backend's completion_tokens when it reports them, else streamed chunks, which undercount), whether it hit the cap (finish_reason "length" when reported), Latin letters (the TTS
cannot say them), and characters outside the TTS vocab after the same normalization the TTS applies. Rows go to
logs/llm_check.jsonl; the summary decides LLM_MAX_TOKENS and whether SYSTEM_PROMPT keeps replies in Bangla script."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from pathlib import Path

from app.core.text import bn_normalize

from voicebot.config import REPO_ROOT, Settings
from voicebot.llm.base import GenerationParams
from voicebot.llm.factory import make_backend

PROMPTS = REPO_ROOT / "bench" / "llm_prompts_bn.txt"
LOGS = REPO_ROOT / "logs"
DEFAULT_VOCAB = Path("/srv/mlops/runs/r-238b721e/export/f5-ckpt/vocab.txt")
TURN_SEP = " >> "


def load_vocab(path: Path) -> set[str]:
    """One token per line (the F5 vocab); the space is a line of its own, so lines are not stripped."""
    return set(Path(path).read_text(encoding="utf-8").split("\n")) - {""}


def _unique(chars) -> list[str]:
    return list(dict.fromkeys(chars))


def check_reply(text: str, tokens: int, max_tokens: int, vocab: set[str], *, truncated: bool | None = None) -> dict:
    """truncated: the backend's own finish_reason == "length" when it reports one; else tokens >= max_tokens."""
    spoken = bn_normalize(text.replace("–", ", ").replace("—", ", "), mode="tts")
    return {
        "tokens": tokens,
        "hit_max_tokens": tokens >= max_tokens if truncated is None else truncated,
        "latin_chars": _unique(c for c in text if c.isascii() and c.isalpha()),
        "missing_vocab": _unique(c for c in spoken if not c.isspace() and c not in vocab) if vocab else [],
    }


def _ask(backend, messages: list[dict], params: GenerationParams) -> dict:
    start, first, parts = time.perf_counter(), None, []
    backend.last_finish_reason = backend.last_usage = None
    for chunk in backend.stream(messages, params, threading.Event()):
        if first is None:
            first = time.perf_counter()
        parts.append(chunk)
    end = time.perf_counter()
    usage = getattr(backend, "last_usage", None)
    reason = getattr(backend, "last_finish_reason", None)
    return {"reply": "".join(parts), "tokens": usage if usage is not None else len(parts),
            "tokens_source": "usage" if usage is not None else "chunks",
            "truncated": (reason == "length") if reason is not None else None,
            "ttft_ms": round((first - start) * 1000) if first is not None else None,
            "total_ms": round((end - start) * 1000)}


def summarize(rows: list[dict]) -> dict:
    tokens = [r["tokens"] for r in rows]
    return {
        "replies": len(rows),
        "chunk_counted": sum(r.get("tokens_source") == "chunks" for r in rows),
        "median_tokens": statistics.median(tokens) if tokens else 0,
        "max_tokens_seen": max(tokens, default=0),
        "replies_hit_max_tokens": sum(r["hit_max_tokens"] for r in rows),
        "replies_with_latin": sum(bool(r["latin_chars"]) for r in rows),
        "missing_vocab": _unique(c for r in rows for c in r["missing_vocab"]),
    }


def main(argv: list[str] | None = None, *, backend_factory=make_backend) -> int:
    ap = argparse.ArgumentParser(prog="python -m voicebot.bn.llm_check", description=__doc__.splitlines()[0])
    ap.add_argument("--max-tokens", type=int, default=None, help="default: LLM_MAX_TOKENS")
    ap.add_argument("--vocab", type=Path, default=DEFAULT_VOCAB)
    ap.add_argument("--prompts", type=Path, default=PROMPTS)
    args = ap.parse_args(argv)

    if args.max_tokens is not None and args.max_tokens < 1:
        ap.error("--max-tokens must be at least 1")
    settings = Settings.load()
    max_tokens = settings.llm_max_tokens if args.max_tokens is None else args.max_tokens
    vocab = load_vocab(args.vocab) if args.vocab.exists() else set()
    if not vocab:
        print(f"vocab {args.vocab} not found: the missing-characters check is skipped", file=sys.stderr)
    prompts = [l.strip() for l in args.prompts.read_text(encoding="utf-8").splitlines() if l.strip()]
    params = GenerationParams(settings.llm_temperature, settings.llm_top_p, max_tokens)
    rows = []
    LOGS.mkdir(parents=True, exist_ok=True)
    out = LOGS / "llm_check.jsonl"
    out.write_text("", encoding="utf-8")   # this run's rows only; each row is appended as soon as it is done
    backend = backend_factory(settings)
    try:
        print(f"backend: {backend.name}  model: {backend.model_label}  max_tokens: {max_tokens}")
        backend.start()
        for line in prompts:
            messages = [{"role": "system", "content": settings.system_prompt}]
            for turn in line.split(TURN_SEP):
                messages.append({"role": "user", "content": turn})
                got = _ask(backend, messages, params)
                messages.append({"role": "assistant", "content": got["reply"]})
            rows.append({"prompt": line, "reply": got["reply"], "ttft_ms": got["ttft_ms"], "total_ms": got["total_ms"],
                         "tokens_source": got["tokens_source"],
                         **check_reply(got["reply"], got["tokens"], max_tokens, vocab, truncated=got["truncated"])})
            with out.open("a", encoding="utf-8") as f:   # a crash or Ctrl-C later keeps the replies so far
                f.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            print(f"{len(rows):2d}. {got['tokens']:4d} tok ({got['tokens_source']})  {got['reply'][:70]!r}")
    finally:
        backend.close()
    s = summarize(rows)
    if s["chunk_counted"]:
        print(f"note: {s['chunk_counted']} replies had no usage from the backend; their token counts are chunk counts (low)")
    print(f"replies: {s['replies']}  tokens median/max: {s['median_tokens']}/{s['max_tokens_seen']}")
    print(f"hit max tokens: {s['replies_hit_max_tokens']}/{s['replies']}")
    print(f"Latin letters: {s['replies_with_latin']}/{s['replies']}")
    print(f"missing from the TTS vocab: {' '.join(s['missing_vocab']) or '(none)'}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
