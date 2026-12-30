"""Synthesizes gen.csv with the project's own F5 voices, in the f5 venv: python stt_numbers_synth.py gen.csv"""
import csv, os, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, soxr
sys.path.insert(0, os.path.expanduser("~/Projects/re-agent/tts-playground"))
from worker_f5 import F5Handler
R = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"))); h = F5Handler(); t0 = time.time(); n = 0
for m in sorted({r["model"] for r in R}):
    todo = [r for r in R if r["model"] == m and not os.path.exists(r["path"])]
    if not todo: continue
    ck = "/srv/mlops/runs/%s/export/f5-ckpt" % m; sr = h.load(ck, "cuda")["sample_rate"]
    for r in todo:
        w = Path(ck, "refs", r["ref"] + ".wav"); out = []
        try: h.synth(r["text"], str(w), w.with_suffix(".txt").read_text(encoding="utf-8").strip(), int(r["seed"]), 16, out.append, fast=True)
        except Exception as e: print("FAIL", r["id"], repr(e)[:200], flush=True); continue
        a = soxr.resample(np.concatenate(out).astype(np.float32), sr, 16000)
        Path(r["path"]).parent.mkdir(parents=True, exist_ok=True); sf.write(r["path"], np.clip(a, -1, 1), 16000, subtype="PCM_16"); n += 1
        if n % 200 == 0: print(n, round(time.time() - t0), "s", flush=True)
print("SYNTH_DONE", n, round(time.time() - t0), flush=True)
