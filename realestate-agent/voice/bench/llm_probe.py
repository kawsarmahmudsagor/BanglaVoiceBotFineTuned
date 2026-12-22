"""Raw LLM latency with the call's real prompt and tools: time to the first event/text for routing and connection variants.
    voice/.venv/bin/python -m bench.llm_probe --n 8"""
from __future__ import annotations

import argparse
import os
import statistics
import time

import httpx
import openai

from reapp.agent.persona import build_system_prompt
from reapp.agent.session_context import resolve_call
from reapp.agent.tools.registry import tools_for
from reapp.services import agent_config_service

URL = "https://openrouter.ai/api/v1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/gpt-6-luna")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--only", default="", help="comma-separated endpoint tags to test instead of every variant")
    args = ap.parse_args()
    key = os.environ["OPENROUTER_API_KEY"]
    r = httpx.get(f"{URL}/models/{args.model}/endpoints", headers={"Authorization": f"Bearer {key}"}).json()["data"]
    tags = []
    for e in r.get("endpoints", []):
        tags.append(e.get("tag"))
        print("endpoint", e.get("tag"), e.get("provider_name"), "ctx", e.get("context_length"), "price", e.get("pricing", {}).get("prompt"),
              "cache", e.get("pricing", {}).get("input_cache_read"), "latency", e.get("latency_last_30m"), "tps", e.get("throughput_last_30m"))
    ud = resolve_call("inbound")
    cfg = agent_config_service.load()
    specs = tools_for(ud.channel, cfg, has_client=False)
    prompt = build_system_prompt(ud, cfg)
    tools = [s.schema for s in specs]
    print("prompt chars", len(prompt))
    variants = {"throughput/new-conn": ({"sort": "throughput"}, False), "throughput/keep-alive": ({"sort": "throughput"}, True),
                "latency/keep-alive": ({"sort": "latency"}, True), "default/keep-alive": (None, True)}
    if args.only:
        variants, tags = {"default/keep-alive": (None, True)}, args.only.split(",")
    for tag in tags:
        variants[f"only {tag}/keep-alive"] = ({"only": [tag]}, True)
    questions = ["আপনাদের অফিস কোথায়?", "হ্যালো", "আপনি কি মানুষ?", "ভাড়া নেব নাকি কিনব?"]
    for name, (prov, keep) in variants.items():
        rows, cached, provs = [], [], []
        client = None
        for i in range(args.n + 1):
            if client is None or not keep:
                client = openai.OpenAI(base_url=URL, api_key=key, http_client=httpx.Client(
                    limits=httpx.Limits(keepalive_expiry=300), timeout=60))
            body = {"reasoning": {"effort": "none", "exclude": True}, "usage": {"include": True}}
            if prov:
                body["provider"] = prov
            t0, first, last, usage, who = time.perf_counter(), None, None, None, None
            try:
                for c in client.chat.completions.create(model=args.model, stream=True, max_tokens=120, temperature=0.3, tools=tools,
                        messages=[{"role": "system", "content": prompt}, {"role": "user", "content": questions[i % 4]}], extra_body=body):
                    who = getattr(c, "provider", None) or who
                    usage = c.usage or usage
                    if c.choices and (c.choices[0].delta.content or c.choices[0].delta.tool_calls) and first is None:
                        first = time.perf_counter() - t0
                last = time.perf_counter() - t0
            except Exception as e:
                print("  error", name, str(e)[:160])
                break
            if i:
                rows.append((first or last, last))
                d = getattr(usage, "prompt_tokens_details", None)
                cached.append((usage.prompt_tokens, getattr(d, "cached_tokens", None)))
                provs.append(who)
        if rows:
            f = sorted(x[0] for x in rows)
            print(f"{name:34s} first p50 {statistics.median(f):.2f} min {f[0]:.2f} max {f[-1]:.2f}  total p50 "
                  f"{statistics.median(x[1] for x in rows):.2f}  tokens/cached {cached[-1]} hits {sum(bool(c[1]) for c in cached)}/{len(cached)}  {sorted(set(map(str, provs)))}")


if __name__ == "__main__":
    main()
