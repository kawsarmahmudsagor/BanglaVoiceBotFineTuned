"""How well speaker isolation (revoice.isolation, by loudness) tells a call's customer from quieter people, on the calls
diar_bench builds. No GPU, no STT.

    python -m bench.iso_bench --speaker NAME=DIR --speaker NAME=DIR ... [--calls 6] [--far-db -8,-14,-20,-30]

customer_db is how much the customer's own loudness varies between turns (+-). clipped is the share of the customer's
speech (within 25 dB of its loud end) that the gate silenced.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from bench.diar_bench import SR, load
from revoice.isolation import NearVoice

CHUNK = 640


def make_call(rng, clips, customer, others, turns, far_db, customer_db, noise_db):
    parts, truth, pos = [], [], 0
    for i in range(turns):
        who = customer if i < 2 or rng.random() < 0.65 else rng.choice(others)
        x = load(rng.choice(clips[who]))[int(0.1 * SR):][:int(rng.choice([0.8, 1.5, 3.0, 5.0]) * SR)]
        db = rng.uniform(-customer_db, customer_db) if who == customer else far_db
        gap = np.zeros(int(rng.uniform(1.5, 7.0) * SR), dtype=np.float32)
        parts += [gap, x * 10 ** ((db - 12) / 20)]
        truth.append((who, pos + len(gap), pos + len(gap) + len(x)))
        pos += len(gap) + len(x)
    audio = np.concatenate(parts)
    audio = audio + np.random.default_rng(0).normal(0, 10 ** (noise_db / 20), len(audio)).astype(np.float32)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16), truth


def run(pcm, truth, customer):
    v, rows, at = NearVoice(), [], 0
    for who, start, end in truth:
        heard, raw = [], []
        for i in range(at, end, CHUNK):
            chunk = pcm[i:i + CHUNK]
            out = np.frombuffer(v.gate(chunk.tobytes()), dtype=np.int16)
            v.feed(chunk.tobytes())
            if i >= start:
                heard.append(bool(out[-len(chunk):].any()))   # word starts given back late are not counted
                raw.append(20 * np.log10(max(1e-5, float(np.sqrt(np.mean((chunk / 32768.0) ** 2))))))
        at = i + CHUNK
        raw, heard = np.array(raw), np.array(heard)
        speech = raw > np.percentile(raw, 90) - 25
        reached = bool(heard.any())
        speaker, note = v.judge_turn(max(0, start - 3200), end, "") if reached else (1, "")
        rows.append((who == customer, reached, speaker, float((speech & ~heard).sum() / max(1, speech.sum())),
                     "in a row" in note))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", action="append", required=True)
    ap.add_argument("--calls", type=int, default=6)
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--far-db", default="-8,-14,-20,-30")
    ap.add_argument("--customer-db", default="0,4")
    ap.add_argument("--noise-db", type=float, default=-65.0)
    a = ap.parse_args()
    clips = {}
    for item in a.speaker:
        name, folder = item.split("=", 1)
        files = sorted(Path(folder).glob("*.wav"))
        clips[name] = random.Random(1).sample(files, min(60, len(files)))
    for customer_db in map(float, a.customer_db.split(",")):
        for far in map(float, a.far_db.split(",")):
            rows = []
            for customer in clips:
                for n in range(a.calls):
                    rng = random.Random(f"{customer}{n}")
                    pcm, truth = make_call(rng, clips, customer, [s for s in clips if s != customer], a.turns, far,
                                           customer_db, a.noise_db)
                    rows += run(pcm, truth, customer)
            mine, other = [r for r in rows if r[0]], [r for r in rows if not r[0]]
            print(json.dumps({"customer_varies_db": customer_db, "other_db": far, "customer_turns": len(mine),
                              "customer_wrongly_ignored": sum(r[2] == 1 for r in mine),
                              "clipped": round(float(np.mean([r[3] for r in mine])), 4), "other_turns": len(other),
                              "other_ignored": sum(r[2] == 1 for r in other),
                              "of_those_never_heard": sum(not r[1] for r in other),
                              "other_took_over": sum(r[4] for r in other)}))


if __name__ == "__main__":
    main()
