"""How well the Nemotron diarizer tells a call's customer from other people, on real clips.

Builds calls out of single-speaker clips: the customer speaks first, then mostly the customer and sometimes someone else
in the room, with pauses (the agent's turns) between. Each utterance is scored the way a call does it: the speaker active
in most of its frames, against the speaker of the customer's first utterance.

    python -m bench.diar_bench --speaker NAME=DIR --speaker NAME=DIR ... [--calls 3] [--streams 3] [--out FILE]
"""
import argparse
import json
import random
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def load(path: Path) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        n = int(len(audio) * SR / sr)
        audio = np.interp(np.arange(n) * sr / SR, np.arange(len(audio)), audio).astype(np.float32)
    peak = float(np.abs(audio).max()) or 1.0
    return audio * (0.5 / peak)


def make_call(rng, clips, customer, others, turns, far_db, noise_db):
    """(audio, [(who, start, end)]): the first two turns are the customer's; short answers (0.8 s) are mixed in."""
    parts, truth, pos = [], [], 0
    for i in range(turns):
        who = customer if i < 2 or not others or rng.random() < 0.65 else rng.choice(others)
        x = load(rng.choice(clips[who]))
        seconds = rng.choice([0.8, 1.5, 3.0, 5.0])
        x = x[int(0.1 * SR):][:int(seconds * SR)]
        if who != customer:
            x = x * 10 ** (far_db / 20)
        gap = np.zeros(int(rng.uniform(1.5, 7.0) * SR), dtype=np.float32)
        parts += [gap, x]
        truth.append((who, pos + len(gap), pos + len(gap) + len(x)))
        pos += len(gap) + len(x)
    parts.append(np.zeros(SR * 2, dtype=np.float32))
    audio = np.concatenate(parts)
    audio = audio + np.random.default_rng(0).normal(0, 10 ** (noise_db / 20), len(audio)).astype(np.float32)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16), truth


def run_call(model, mode, pcm):
    from voicebot.diarizer import Diarizer
    d = Diarizer(model, mode=mode)
    lag = 0
    for i in range(0, len(pcm), 320):
        d.feed(pcm[i:i + 320].tobytes())
        while d.process(0):
            pass
        lag = max(lag, d.position() - d.covered())
    return d, lag


def gpu_mb() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.split()[0])


def main() -> None:
    from voicebot.diarizer import MODES, NemotronModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--speaker", action="append", required=True)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--streams", type=int, default=3)
    ap.add_argument("--modes", default="ultra_low_latency")
    ap.add_argument("--far-db", type=float, default=-8.0)
    ap.add_argument("--noise-db", type=float, default=-55.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    clips = {}
    for item in a.speaker:
        name, folder = item.split("=", 1)
        files = sorted(Path(folder).glob("*.wav"))
        clips[name] = random.Random(1).sample(files, min(60, len(files)))
    before = gpu_mb()
    t0 = time.perf_counter()
    model = NemotronModel()
    model.load()
    load_s = time.perf_counter() - t0
    result = {"load_s": round(load_s, 1), "modes": {}}
    for mode in a.modes.split(","):
        assert mode in MODES
        rows, lags, rtfs = [], [], []
        for customer in clips:
            for n in range(a.calls):
                rng = random.Random(f"{customer}{n}")
                others = [] if n == 0 else [s for s in clips if s != customer]   # the first call: nobody else
                pcm, truth = make_call(rng, clips, customer, others, a.turns, a.far_db, a.noise_db)
                d, lag = run_call(model, mode, pcm)
                rtfs.append(d.rtf())
                lags.append(lag / 16)
                heard = [d.speaker_between(s - 3200, e) for _, s, e in truth]
                primary = next((h for h in heard if h is not None), None)
                for (who, s, e), h in zip(truth, heard):
                    rows.append({"call": f"{customer}-{n}", "customer": customer, "who": who, "s": (e - s) / SR,
                                 "heard": h, "primary": primary})
        mine = [r for r in rows if r["who"] == r["customer"]]
        other = [r for r in rows if r["who"] != r["customer"]]
        wrong = [r for r in mine if r["heard"] not in (r["primary"], None)]
        caught = [r for r in other if r["heard"] not in (r["primary"], None)]
        result["modes"][mode] = {
            "customer_turns": len(mine), "customer_wrongly_ignored": len(wrong),
            "other_turns": len(other), "other_ignored": len(caught), "unknown": sum(r["heard"] is None for r in rows),
            "primary_not_0": sum({r["call"]: r["primary"] for r in rows}[c] != 0 for c in {r["call"] for r in rows}),
            "max_lag_ms": round(max(lags)), "rtf": round(sum(rtfs) / len(rtfs), 3),
            "wrong": wrong, "missed": [r for r in other if r not in caught]}
    pcm, _ = make_call(random.Random(7), clips, next(iter(clips)), [], 8, a.far_db, a.noise_db)
    done = []
    threads = [threading.Thread(target=lambda: done.append(run_call(model, a.modes.split(",")[0], pcm)[0].rtf()))
               for _ in range(a.streams)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    result["rtf_concurrent"] = [round(x, 3) for x in done]
    result["gpu_mb"] = gpu_mb() - before
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in result["modes"].values():
        m["wrong"], m["missed"] = m["wrong"][:12], m["missed"][:12]
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
