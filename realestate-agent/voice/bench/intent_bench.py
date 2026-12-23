"""Jev, the argument writer and the quick line against labelled messages, with the real models (costs money: --max-usd).

    python -m bench.intent_bench --jev --lines google/gemini-3.5-flash-lite --args google/gemini-3.5-flash-lite --max-usd 0.03
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from reapp.agent.tools.registry import _SPECS
from reapp.services import agent_config_service
from revoice.jev_profile import REAL_ESTATE
from voicebot.jev import intent, quick_line
from voicebot.jev.small_models import SmallModelError, SmallModels, Spend

TOOLS = [s for s in _SPECS if s.name in ("search_apartments", "search_offers", "update_booking_form", "book_appointment", "end_call")]
SCHEMAS = {s.name: s.schema for s in TOOLS}


def ms(values):
    values = sorted(values)
    return f"median {statistics.median(values):.0f} ms, p90 {values[int(len(values) * .9)]:.0f} ms" if values else "-"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--jev", nargs="*", default=None)
    p.add_argument("--lines", nargs="*", default=[])
    p.add_argument("--args", nargs="*", default=[])
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--max-usd", type=float, required=True)
    a = p.parse_args()
    data = json.loads((Path(__file__).parent / "intent_cases.json").read_text(encoding="utf-8"))
    cases = data["cases"]
    key = agent_config_service.load().api_key or os.environ["OPENROUTER_API_KEY"]
    models, spend = SmallModels(key), Spend()
    models.warm()
    states = [intent.turn_state([*data["histories"][c[0]], {"role": "user", "content": c[1]}]) for c in cases]

    def timed(fn):
        if spend.cost >= a.max_usd:
            raise SystemExit(f"stopped: ${spend.cost:.4f} spent")
        t = time.perf_counter()
        try:
            return fn(), (time.perf_counter() - t) * 1000
        except SmallModelError as exc:
            return exc, (time.perf_counter() - t) * 1000

    for model in (a.jev if a.jev is not None else []) or ([intent.JEV_MODEL] if a.jev is not None else []):
        before, right, sure, wrong_start, times = spend.cost, 0, 0, 0, []
        for c, s in zip(cases, states):
            got, took = timed(lambda: intent.decide(models, REAL_ESTATE, s, list(SCHEMAS), model=model, timeout=6, spend=spend))
            times.append(took)
            if isinstance(got, Exception):
                print("  FAIL", c[1], got)
                continue
            ok = got.next in c[2].split("|")
            right += ok
            sure += REAL_ESTATE.sure_lookup(got) is not None and ok
            wrong_start += REAL_ESTATE.sure_lookup(got) is not None and not ok
            if not ok or got.several >= .5 or (got.next in REAL_ESTATE.lookups and REAL_ESTATE.sure_lookup(got) is None):
                print(f"  {'ok   ' if ok else 'WRONG'} {got.next} p={got.p:.2f} several={got.several:.2f} want={c[2]} | {c[1]}")
        lookups = sum(c[2] in REAL_ESTATE.lookups for c in cases)
        print(f"JEV {model}: {right}/{len(cases)} right, {sure}/{lookups} searches started, {wrong_start} wrong starts, "
              f"{ms(times)}, ${spend.cost - before:.5f}\n")

    for model in a.args:
        before, right, n, bad, times = spend.cost, 0, 0, 0, []
        for c, s in list(zip(cases, states))[::a.every]:
            if c[2] not in REAL_ESTATE.lookups:
                continue
            got, took = timed(lambda: intent.write_arguments(models, REAL_ESTATE, s, list(SCHEMAS.values()), model=model, timeout=6, spend=spend))
            n += 1
            times.append(took)
            args = None if isinstance(got, Exception) else intent.valid_arguments(got.get(c[2]), SCHEMAS[c[2]])
            want = c[3]
            ok = args == want if want is not None else True
            right += ok
            bad += args is None
            if not ok or want is None:
                print(f"  {'?    ' if want is None else 'DIFF '} {args if args is not None else got} want={want} | {c[1]}")
        print(f"ARGS {model}: {right}/{n} as expected, {bad} unusable, {ms(times)}, ${spend.cost - before:.5f}\n")

    for model in a.lines:
        before, times, dropped, n = spend.cost, [], 0, 0
        for c, s in list(zip(cases, states))[::a.every]:
            if c[2] not in (*REAL_ESTATE.lookups, "booking"):
                continue
            got, took = timed(lambda: quick_line.write_line(models, REAL_ESTATE, s, model=model, timeout=6, spend=spend))
            n += 1
            times.append(took)
            heard = json.dumps(s, ensure_ascii=False)
            line = None if isinstance(got, Exception) else quick_line.safe_line(got, heard)
            dropped += line is None
            print(f"  {'DROP' if line is None else '    '} {str(got).strip()!r} | {c[1]}")
        print(f"LINES {model}: {n - dropped}/{n} usable, {ms(times)}, ${spend.cost - before:.5f}\n")
    print(f"total ${spend.cost:.5f}")


if __name__ == "__main__":
    main()
