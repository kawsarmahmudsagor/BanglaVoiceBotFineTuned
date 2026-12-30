"""Compare Gemma 4 E4B base and fine-tuned checkpoints on fixed Sellora / seller queries.

Each model is a GGUF served by llama-server (OpenAI API, --jinja). The script starts the server for one model, runs
every case, stops it, and moves on. Decoding is greedy (temperature 0) so runs repeat.

    python -X utf8 llm-compare/compare.py run --config llm-compare/models.local.json --out var/llm-compare/<name>
    python -X utf8 llm-compare/compare.py report --out var/llm-compare/<name>
    python -X utf8 llm-compare/compare.py judge --out var/llm-compare/<name> --judge-url http://host:11434/v1 --judge-model gemma4:26b

Tracks: A = cases_chat.json, B = cases_tools.json, C = 20 rows of the sellora-ecommerce@v1 test split (reference
replies). Only the standard library is used; the mock shop and prompts come from voice-agent/server/voicebot/shop.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "voice-agent" / "server"))
from voicebot.shop.mock_shop import MockShop  # noqa: E402
from voicebot.shop.sellora import SELLORA_RAG_TEMPLATE, SELLORA_SYSTEM_PROMPT  # noqa: E402
from voicebot.shop.tools_v1 import SELLER_RAG_TEMPLATE, SELLER_SYSTEM_PROMPT, TOOLS  # noqa: E402

RAG_FILE = REPO / "voice-agent" / "mock_rag.txt"
SELLORA_DATA = REPO / "model-specification/LLM/gemma-4-e4b-it/datasets/sellora-ecommerce/v1/data.jsonl"
MAX_ROUNDS = 4          # as voicebot.tool_loop
THINKING_OFF = {"enable_thinking": False}
TRACK_C_N = 20

# ---------------------------------------------------------------- text helpers

BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
NUM_WORDS = {"ফাইভ": "5", "টেন": "10", "হান্ড্রেড": "100"}   # spelled-out numbers in mock_rag.txt
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\U0001F000-\U0001F2FF]")
MARKDOWN = re.compile(r"(\*\*|__|`|^\s{0,3}#{1,6}\s|^\s*[-*•]\s|^\s*\d+[.)]\s|^\s*\|)", re.M)
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
SENT_END = re.compile(r"[।?!.]+")
THOUGHT = re.compile(r"<\|?channel\|?>|<think>|thought\n", re.I)


def norm(s: str) -> str:
    return (s or "").translate(BN_DIGITS).lower()


def numbers(s: str) -> set[str]:
    t = norm(s)
    for w, d in NUM_WORDS.items():
        t = t.replace(w, f" {d} ")
    return {n.replace(",", "") for n in NUMBER.findall(t)}


def bangla_ratio(s: str) -> float:
    bn = sum(1 for c in s if "\u0980" <= c <= "\u09ff" and c.isalpha())
    latin = sum(1 for c in s if c.isascii() and c.isalpha())
    return bn / (bn + latin) if bn + latin else 0.0


def foreign_script(s: str) -> list[str]:
    """Letters that are neither Bangla nor Latin (e.g. Devanagari, Sinhala): wrong script for a Bangla voice bot."""
    return sorted({c for c in s if c.isalpha() and not c.isascii() and not "ঀ" <= c <= "৿"})


def sentences(s: str) -> int:
    return len([p for p in SENT_END.split(s) if p.strip()])


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """chrF (character n-grams 1..6, spaces removed, beta 2), 0-100."""
    h, r = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    precs, recs = [], []
    for k in range(1, n + 1):
        hg = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rg = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hg or not rg:
            continue
        m = sum((hg & rg).values())
        precs.append(m / sum(hg.values()))
        recs.append(m / sum(rg.values()))
    if not precs:
        return 0.0
    p, rc = sum(precs) / len(precs), sum(recs) / len(recs)
    return 0.0 if p + rc == 0 else 100 * (1 + beta ** 2) * p * rc / (beta ** 2 * p + rc)


# ---------------------------------------------------------------- cases

def rag_paragraphs() -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", RAG_FILE.read_text(encoding="utf-8")) if p.strip()]


def load_track(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def track_c() -> dict:
    """TRACK_C_N test rows of sellora-ecommerce@v1, one per category (most common categories first, first row of
    each in file order), so the pick is fixed."""
    rows = [json.loads(l) for l in SELLORA_DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    test = [r for r in rows if r.get("split") == "test"]
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in test:
        by_cat[(r.get("metadata") or {}).get("category") or "?"].append(r)
    cats = sorted(by_cat, key=lambda c: (-len(by_cat[c]), c))[:TRACK_C_N]
    convs = []
    for i, c in enumerate(cats, 1):
        msgs = by_cat[c][0]["messages"]
        convs.append({"id": f"C{i:02d}", "section": c, "system": msgs[0]["content"],
                      "history": msgs[1:-2], "turns": [{"user": msgs[-2]["content"], "reference": msgs[-1]["content"],
                                                        "expected": msgs[-1]["content"]}]})
    return {"track": "C", "title": "Sellora in-domain (sellora-ecommerce@v1 test rows, reference replies)",
            "conversations": convs}


# ---------------------------------------------------------------- llama-server

def http_json(url: str, body: dict | None = None, timeout: float = 600) -> dict:
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def healthy(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


class Server:
    """Runs cfg['server_cmd'] with {model} filled in, waits for /health, stops it (and cfg['stop_cmd'] if set)."""

    def __init__(self, cfg: dict, model: dict, log_path: Path) -> None:
        self.cfg, self.model, self.log_path = cfg, model, log_path
        self.base = cfg.get("base_url", "http://127.0.0.1:8090")
        self.proc = None

    def __enter__(self) -> "Server":
        if healthy(self.base):
            raise SystemExit(f"{self.base} already answers /health: stop that server first")
        cmd = self.cfg["server_cmd"].format(model=self.model["gguf"], **self.cfg.get("vars", {}))
        self.log = open(self.log_path, "w", encoding="utf-8")
        print(f"  start: {cmd}", flush=True)
        argv = shlex.split(cmd)
        if Path(argv[0]).is_file():   # a relative exe path: Windows CreateProcess wants it absolute
            argv[0] = str(Path(argv[0]).resolve())
        self.proc = subprocess.Popen(argv, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + float(self.cfg.get("start_timeout", 600))
        while not healthy(self.base):
            if self.proc.poll() is not None:
                raise SystemExit(f"llama-server exited ({self.proc.returncode}); see {self.log_path}")
            if time.monotonic() > deadline:
                self.__exit__()
                raise SystemExit(f"llama-server not healthy in time; see {self.log_path}")
            time.sleep(1)
        return self

    def __exit__(self, *exc) -> None:
        if self.cfg.get("stop_cmd"):
            subprocess.run(self.cfg["stop_cmd"], shell=True, capture_output=True)
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "log", None):
            self.log.close()


def chat(base: str, messages: list[dict], gen: dict, tools: list | None = None, tool_choice: str | None = None) -> dict:
    body = {"model": "m", "messages": messages, "temperature": gen.get("temperature", 0.0),
            "top_p": gen.get("top_p", 1.0), "max_tokens": gen.get("max_tokens", 384), "seed": gen.get("seed", 7),
            "chat_template_kwargs": THINKING_OFF}
    if tools:
        body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
    t0 = time.monotonic()
    out = http_json(f"{base}/v1/chat/completions", body)
    ms = (time.monotonic() - t0) * 1000
    ch = out["choices"][0]
    msg = ch["message"]
    timings = out.get("timings") or {}
    return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or [],
            "finish": ch.get("finish_reason"), "ms": ms,
            "completion_tokens": (out.get("usage") or {}).get("completion_tokens"),
            "prompt_tokens": (out.get("usage") or {}).get("prompt_tokens"),
            "tok_s": timings.get("predicted_per_second"), "ttft_ms": timings.get("prompt_ms")}


# ---------------------------------------------------------------- running

def system_for(track: str, conv: dict, turn: dict, paras: list[str]) -> str:
    if track == "C":
        return conv["system"]
    rag = turn.get("rag", conv.get("rag")) or []
    if track == "A":
        base, tpl = SELLORA_SYSTEM_PROMPT, SELLORA_RAG_TEMPLATE
    else:
        base, tpl = SELLER_SYSTEM_PROMPT, SELLER_RAG_TEMPLATE
    if not rag:
        return base
    return base + "\n\n" + tpl.replace("{context}", "\n\n".join(paras[i] for i in rag))


def run_turn(base: str, msgs: list[dict], gen: dict, tools: list | None, shop: MockShop | None) -> dict:
    """One reply. With tools: the voice agent's loop (up to MAX_ROUNDS tool rounds, then tool_choice none)."""
    steps, calls, reqs = [], [], []
    work = list(msgs)
    for round_no in range(MAX_ROUNDS + 1):
        last = round_no == MAX_ROUNDS
        r = chat(base, work, gen, tools, "none" if (tools and last) else None)
        reqs.append(r)
        if not tools or last or not r["tool_calls"]:
            break
        step = [{"role": "assistant", "content": None, "tool_calls": [
            {"id": tc.get("id") or f"call_{len(calls) + i + 1}", "type": "function",
             "function": {"name": tc["function"]["name"], "arguments": tc["function"].get("arguments") or "{}"}}
            for i, tc in enumerate(r["tool_calls"])]}]
        for tc in step[0]["tool_calls"]:
            name, raw = tc["function"]["name"], tc["function"]["arguments"]
            try:
                args = json.loads(raw)
                result, valid = shop.call(name, args), True
            except json.JSONDecodeError as e:
                args, result, valid = raw, {"error": f"arguments are not valid JSON: {e}"}, False
            calls.append({"name": name, "arguments": args, "valid_json": valid, "result": result})
            step.append({"role": "tool", "tool_call_id": tc["id"], "name": name,
                         "content": json.dumps(result, ensure_ascii=False)})
        work.extend(step)
        steps.extend(step)
    final = reqs[-1]
    return {"reply": final["content"], "finish": final["finish"], "calls": calls, "steps": steps,
            "rounds": len(reqs), "ms": sum(r["ms"] for r in reqs),
            "first_ms": reqs[0]["ms"], "completion_tokens": sum(r["completion_tokens"] or 0 for r in reqs),
            "tok_s": final["tok_s"], "prompt_tokens": reqs[0]["prompt_tokens"]}


def run_model(cfg: dict, model: dict, tracks: list[dict], out: Path, gen: dict) -> list[dict]:
    paras = rag_paragraphs()
    rows = []
    with Server(cfg, model, out / f"llama-server-{model['name']}.log") as srv:
        for tr in tracks:
            t = tr["track"]
            tools = TOOLS if t == "B" else None
            for conv in tr["conversations"]:
                shop = MockShop.load() if t == "B" else None
                history = list(conv.get("history", []))
                for ti, turn in enumerate(conv["turns"]):
                    system = system_for(t, conv, turn, paras)
                    msgs = [{"role": "system", "content": system}, *history, {"role": "user", "content": turn["user"]}]
                    res = run_turn(srv.base, msgs, gen, tools, shop)
                    allowed = numbers(system) | set().union(*(numbers(m.get("content") or "") for m in msgs)) \
                        | set().union(*(numbers(json.dumps(c["result"], ensure_ascii=False)) for c in res["calls"]))
                    row = {"model": model["name"], "track": t, "conv": conv["id"], "section": conv.get("section"),
                           "turn": ti + 1, "user": turn["user"], "expected": turn.get("expected", ""),
                           "case": {k: turn[k] for k in ("expect", "forbid", "tool", "args", "reference", "allow_numbers")
                                    if k in turn}, "allowed_numbers": sorted(allowed), **res}
                    rows.append(row)
                    print(f"  {model['name']} {conv['id']}.{ti + 1} {res['ms']:.0f} ms "
                          f"{'calls=' + ','.join(c['name'] for c in res['calls']) if res['calls'] else ''}", flush=True)
                    history = [*history, {"role": "user", "content": turn["user"]}, *res["steps"],
                               {"role": "assistant", "content": res["reply"]}]
    return rows


# ---------------------------------------------------------------- scoring

def contains(text: str, alt: str) -> bool:
    return norm(alt) in norm(text)


def score(row: dict) -> dict:
    reply, case = row["reply"], row["case"]
    s: dict = {}
    groups = case.get("expect") or []
    hits = [any(contains(reply, a) for a in g) for g in groups]
    s["fact_recall"] = sum(hits) / len(hits) if groups else None
    s["facts_all"] = all(hits) if groups else None
    s["forbid_hits"] = [f for f in case.get("forbid", []) if contains(reply, f)]
    allowed = set(row["allowed_numbers"]) | set(case.get("allow_numbers", []))
    s["invented_numbers"] = sorted(n for n in numbers(reply) if n not in allowed)
    s["markdown"] = bool(MARKDOWN.search(reply))
    s["emoji"] = bool(EMOJI.search(reply))
    s["thought_leak"] = bool(THOUGHT.search(reply))
    s["foreign_script"] = "".join(foreign_script(reply))
    s["empty"] = not reply.strip()
    s["truncated"] = row["finish"] == "length"
    s["chars"] = len(reply)
    s["sentences"] = sentences(reply)
    s["bangla_ratio"] = bangla_ratio(reply)
    s["tumi"] = bool(re.search(r"(^|\s)(তুমি|তোমার|তোমাকে)", reply))
    if "reference" in case:
        s["chrf"] = chrf(reply, case["reference"])
    if row["track"] == "B":
        want = case.get("tool") or []
        first = row["calls"][0]["name"] if row["calls"] else "none"
        s["tool_first"] = first
        s["tool_ok"] = first in want if want else None
        s["called_any_expected"] = any(c["name"] in want for c in row["calls"]) or ("none" in want and not row["calls"])
        s["invalid_json_calls"] = sum(not c["valid_json"] for c in row["calls"])
        s["tool_errors"] = sum(1 for c in row["calls"] if isinstance(c["result"], dict) and "error" in c["result"])
        if case.get("args") and first != "none" and first in want:
            got = row["calls"][0]["arguments"] if isinstance(row["calls"][0]["arguments"], dict) else {}
            s["args_ok"] = all(norm(str(v)) in norm(json.dumps(got.get(k, ""), ensure_ascii=False))
                               for k, v in case["args"].items())
        else:
            s["args_ok"] = None
    return s


def mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for (m, t), rs in sorted(group(rows, lambda r: (r["model"], r["track"])).items()):
        sc = [r["score"] for r in rs]
        d = {"turns": len(rs),
             "fact_recall": mean(s["fact_recall"] for s in sc),
             "facts_all": mean(None if s["facts_all"] is None else float(s["facts_all"]) for s in sc),
             "forbid_hit_rate": mean(float(bool(s["forbid_hits"])) for s in sc),
             "invented_number_rate": mean(float(bool(s["invented_numbers"])) for s in sc),
             "markdown_rate": mean(float(s["markdown"]) for s in sc),
             "emoji_rate": mean(float(s["emoji"]) for s in sc),
             "thought_leak_rate": mean(float(s["thought_leak"]) for s in sc),
             "foreign_script_rate": mean(float(bool(s["foreign_script"])) for s in sc),
             "empty_rate": mean(float(s["empty"]) for s in sc),
             "truncated_rate": mean(float(s["truncated"]) for s in sc),
             "tumi_rate": mean(float(s["tumi"]) for s in sc),
             "bangla_ratio": mean(s["bangla_ratio"] for s in sc),
             "avg_chars": mean(s["chars"] for s in sc),
             "avg_sentences": mean(s["sentences"] for s in sc),
             "short_rate": mean(float(s["sentences"] <= 3) for s in sc),
             "avg_ms": mean(r["ms"] for r in rs),
             "avg_first_ms": mean(r["first_ms"] for r in rs),
             "avg_tok_s": mean(r["tok_s"] for r in rs),
             "avg_completion_tokens": mean(r["completion_tokens"] for r in rs)}
        if t == "C":
            d["chrf"] = mean(s.get("chrf") for s in sc)
        if t == "B":
            d["tool_first_acc"] = mean(None if s["tool_ok"] is None else float(s["tool_ok"]) for s in sc)
            d["tool_any_acc"] = mean(float(s["called_any_expected"]) for s in sc)
            d["args_acc"] = mean(None if s["args_ok"] is None else float(s["args_ok"]) for s in sc)
            d["no_call_correct"] = mean(float(s["tool_first"] == "none") for r, s in zip(rs, sc)
                                        if r["case"].get("tool") == ["none"]) if any(
                r["case"].get("tool") == ["none"] for r in rs) else None
            d["invalid_json_calls"] = sum(s["invalid_json_calls"] for s in sc)
            d["tool_error_results"] = sum(s["tool_errors"] for s in sc)
            d["calls_total"] = sum(len(r["calls"]) for r in rs)
        if any("judge" in r for r in rs):
            for k in ("correct", "grounded", "natural"):
                d[f"judge_{k}"] = mean((r.get("judge") or {}).get(k) for r in rs)
        out.setdefault(m, {})[t] = d
    return out


def group(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return g


# ---------------------------------------------------------------- report

METRICS = [  # (key, label, format, better)
    ("fact_recall", "Expected facts found", "pct", "high"),
    ("facts_all", "Turns with all facts", "pct", "high"),
    ("forbid_hit_rate", "Turns saying a forbidden thing", "pct", "low"),
    ("invented_number_rate", "Turns with an invented number", "pct", "low"),
    ("tool_first_acc", "Right first tool (or none)", "pct", "high"),
    ("tool_any_acc", "Right tool anywhere in the turn", "pct", "high"),
    ("args_acc", "Right arguments (when right tool)", "pct", "high"),
    ("no_call_correct", "No call when none is needed", "pct", "high"),
    ("invalid_json_calls", "Calls with invalid JSON", "int", "low"),
    ("tool_error_results", "Calls the shop rejected", "int", "low"),
    ("chrf", "chrF vs reference reply", "f1", "high"),
    ("judge_correct", "Judge: correct (0-2)", "f2", "high"),
    ("judge_grounded", "Judge: grounded (0-2)", "f2", "high"),
    ("judge_natural", "Judge: natural spoken Bangla (0-2)", "f2", "high"),
    ("markdown_rate", "Markdown", "pct", "low"),
    ("emoji_rate", "Emoji", "pct", "low"),
    ("thought_leak_rate", "Thinking-channel leak", "pct", "low"),
    ("foreign_script_rate", "Other script (Hindi, Sinhala...)", "pct", "low"),
    ("empty_rate", "Empty reply", "pct", "low"),
    ("truncated_rate", "Hit max_tokens", "pct", "low"),
    ("tumi_rate", "Says তুমি (informal)", "pct", "low"),
    ("bangla_ratio", "Bangla letters share", "pct", "high"),
    ("short_rate", "1-3 sentences", "pct", "high"),
    ("avg_sentences", "Avg sentences", "f1", None),
    ("avg_chars", "Avg reply chars", "int", None),
    ("avg_completion_tokens", "Avg generated tokens", "int", None),
    ("avg_first_ms", "Avg first request ms", "int", "low"),
    ("avg_ms", "Avg turn ms (all rounds)", "int", "low"),
    ("avg_tok_s", "Avg decode tok/s", "int", "high"),
]


def fmt(v, f: str) -> str:
    if v is None:
        return "–"
    if f == "pct":
        return f"{100 * v:.0f}%"
    if f == "int":
        return f"{v:.0f}"
    if f == "f2":
        return f"{v:.2f}"
    return f"{v:.1f}"


def md_cell(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def flags(row: dict) -> str:
    s = row["score"]
    out = []
    if s["fact_recall"] is not None:
        out.append(f"facts {round(100 * s['fact_recall'])}%")
    if row["track"] == "B":
        out.append(f"tool {'✓' if s['tool_ok'] else '✗'} {s['tool_first']}")
        if s["args_ok"] is not None:
            out.append(f"args {'✓' if s['args_ok'] else '✗'}")
    if s["forbid_hits"]:
        out.append("FORBIDDEN: " + ", ".join(s["forbid_hits"]))
    if s["invented_numbers"]:
        out.append("invented: " + ", ".join(s["invented_numbers"]))
    for k, lab in (("markdown", "markdown"), ("emoji", "emoji"), ("thought_leak", "thought leak"),
                   ("truncated", "truncated"), ("empty", "EMPTY"), ("tumi", "তুমি")):
        if s[k]:
            out.append(lab)
    if s["foreign_script"]:
        out.append("other script: " + s["foreign_script"])
    if "chrf" in s:
        out.append(f"chrF {s['chrf']:.0f}")
    if row.get("judge"):
        j = row["judge"]
        out.append(f"judge {j.get('correct')}/{j.get('grounded')}/{j.get('natural')}")
    out.append(f"{row['ms']:.0f} ms")
    return " · ".join(out)


def write_report(out: Path, meta: dict, rows: list[dict]) -> None:
    models = [m["name"] for m in meta["models"]]
    summ = summarize(rows)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    titles = {"A": load_track("cases_chat.json")["title"], "B": load_track("cases_tools.json")["title"],
              "C": "Sellora in-domain (sellora-ecommerce@v1 test rows, reference replies)"}
    L = [f"# Gemma 4 E4B: base vs fine-tuned checkpoints", "",
         f"Run {meta['started']} on {meta.get('host', '?')}. All models Q4_K_M GGUF in llama-server `--jinja`, "
         f"thinking off, temperature {meta['gen'].get('temperature', 0)}, max_tokens {meta['gen'].get('max_tokens', 384)}.", ""]
    L += ["| Model | Name | GGUF |", "|---|---|---|"]
    L += [f"| {m['name']} | {m.get('label', '')} | `{m['gguf']}` |" for m in meta["models"]]
    L += ["", "Tracks:", ""]
    L += [f"- **{t}**: {titles[t]}" for t in sorted({r['track'] for r in rows})]
    L += ["", "## Summary", ""]
    for t in sorted({r["track"] for r in rows}):
        L += [f"### Track {t}: {titles[t]}", "", "| Metric | " + " | ".join(models) + " |",
              "|---|" + "---|" * len(models)]
        for key, lab, f, better in METRICS:
            vals = [summ.get(m, {}).get(t, {}).get(key) for m in models]
            if all(v is None for v in vals):
                continue
            best = None
            nums = [v for v in vals if v is not None]
            if better and len(set(nums)) > 1:
                best = max(nums) if better == "high" else min(nums)
            cells = [("**" + fmt(v, f) + "**") if (best is not None and v == best) else fmt(v, f) for v in vals]
            L.append(f"| {lab} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["Bold = best. Fact and forbidden checks are text matches against the case's expected alternatives, so a "
          "correct reply in other words can miss; read the outputs below. 'Invented number' = a number in the reply "
          "that is not in the prompt, the knowledge-base notes, the conversation or a tool result.", ""]
    L += ["## Outputs", ""]
    by_case = group(rows, lambda r: (r["track"], r["conv"], r["turn"]))
    for (t, c, ti) in sorted(by_case):
        rs = {r["model"]: r for r in by_case[(t, c, ti)]}
        r0 = next(iter(rs.values()))
        L += [f"### {c}.{ti} ({r0['section']})", "", f"**User:** {r0['user']}", "",
              f"**Expected:** {r0['expected']}", ""]
        for m in models:
            r = rs.get(m)
            if r is None:
                continue
            L.append(f"**{m}** — {flags(r)}")
            L.append("")
            for call in r["calls"]:
                L.append(f"> tool `{call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})` → "
                         f"`{json.dumps(call['result'], ensure_ascii=False)[:300]}`")
                L.append(">")
            L.append("> " + (md_cell(r["reply"]) or "*(empty)*"))
            L.append("")
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")


# ---------------------------------------------------------------- judge (optional)

JUDGE_PROMPT = """You grade a Bangla e-commerce assistant's reply. Return JSON only:
{{"correct": 0-2, "grounded": 0-2, "natural": 0-2, "note": "<one short English sentence>"}}
correct: 2 = answers the customer as the expected answer describes, 1 = partly, 0 = wrong or unhelpful.
grounded: 2 = every store fact (price, stock, charge, date, order state, policy) comes from the context or tool
results, 1 = a minor unsupported detail, 0 = invents facts or promises.
natural: 2 = short, polite, natural Bangladeshi Bangla fit to be spoken aloud (no markdown/emoji/lists),
1 = understandable but long or stiff, 0 = not Bangla, broken, or unusable as speech.

Context the assistant had (system prompt and notes):
{system}

Tool calls it made and their results:
{calls}

Conversation so far:
{history}

Customer: {user}
Expected answer (guide, other wording is fine): {expected}
Assistant reply: {reply}"""


def judge(out: Path, url: str, model: str) -> None:
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    paras = rag_paragraphs()
    tracks = {"A": load_track("cases_chat.json"), "B": load_track("cases_tools.json"), "C": track_c()}
    convs = {c["id"]: c for t in tracks.values() for c in t["conversations"]}
    hist_by_model: dict = defaultdict(list)
    for r in rows:
        conv = convs[r["conv"]]
        turn = conv["turns"][r["turn"] - 1]
        key = (r["model"], r["conv"])
        if r["turn"] == 1:
            hist_by_model[key] = [f"{m['role']}: {m['content']}" for m in conv.get("history", [])]
        prompt = JUDGE_PROMPT.format(
            system=system_for(r["track"], conv, turn, paras),
            calls="\n".join(f"{c['name']}({json.dumps(c['arguments'], ensure_ascii=False)}) -> "
                            f"{json.dumps(c['result'], ensure_ascii=False)}" for c in r["calls"]) or "(none)",
            history="\n".join(hist_by_model[key]) or "(start)", user=r["user"], expected=r["expected"],
            reply=r["reply"] or "(empty)")
        body = {"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"}}
        try:
            txt = http_json(f"{url.rstrip('/')}/chat/completions", body)["choices"][0]["message"]["content"]
            r["judge"] = json.loads(txt[txt.find("{"): txt.rfind("}") + 1])
        except Exception as e:  # keep going: one bad grade must not lose the rest
            r["judge"] = {"error": str(e)}
        print(f"  judge {r['model']} {r['conv']}.{r['turn']}: {r['judge']}", flush=True)
        hist_by_model[key] += [f"user: {r['user']}", f"assistant: {r['reply']}"]
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- CLI

def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--models", help="comma list of model names from the config (default all)")
    p.add_argument("--tracks", default="A,B,C")
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p = sub.add_parser("judge")
    p.add_argument("--out", required=True)
    p.add_argument("--judge-url", required=True, help="OpenAI-compatible base URL ending in /v1")
    p.add_argument("--judge-model", required=True)
    p = sub.add_parser("list")
    a = ap.parse_args()

    if a.cmd == "list":
        for t in (load_track("cases_chat.json"), load_track("cases_tools.json"), track_c()):
            n = sum(len(c["turns"]) for c in t["conversations"])
            print(f"track {t['track']}: {len(t['conversations'])} conversations, {n} turns  ({t['title']})")
        return
    out = Path(a.out)
    if a.cmd == "run":
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
        out.mkdir(parents=True, exist_ok=True)
        models = [m for m in cfg["models"] if not a.models or m["name"] in a.models.split(",")]
        for m in models:
            if not Path(m["gguf"]).is_file() and not cfg.get("skip_file_check"):
                raise SystemExit(f"missing GGUF for {m['name']}: {m['gguf']}")
        want = a.tracks.split(",")
        tracks = [t for t in (load_track("cases_chat.json"), load_track("cases_tools.json"), track_c())
                  if t["track"] in want]
        gen = cfg.get("gen", {})
        meta = {"started": time.strftime("%Y-%m-%d %H:%M"), "host": cfg.get("host"), "models": models, "gen": gen,
                "tracks": want}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        res_path = out / "results.jsonl"
        done = set()
        if res_path.exists():   # resume: keep finished models
            done = {json.loads(l)["model"] for l in res_path.read_text(encoding="utf-8").splitlines() if l.strip()}
        for m in models:
            if m["name"] in done:
                print(f"skip {m['name']}: already in results.jsonl")
                continue
            print(f"model {m['name']}", flush=True)
            rows = run_model(cfg, m, tracks, out, gen)
            with open(res_path, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.cmd == "judge":
        judge(out, a.judge_url, a.judge_model)
    rows = [json.loads(l) for l in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        r["score"] = score(r)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    write_report(out, meta, rows)
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
