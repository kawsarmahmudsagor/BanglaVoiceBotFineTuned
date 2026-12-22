"""PhoneReader end to end on phone_stt's clips: correct, wrong and unread numbers per style, and the time per clip.
    python -m bench.phone_e2e DIR [DIR...]"""
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.customer_audio import load16k
from revoice import phone_reader as p

reader = p.PhoneReader.load(p.DEFAULT_MODELS)
silence = np.zeros(8000, np.float32)
for folder in sys.argv[1:]:
    ok, wrong, total, ms = Counter(), Counter(), Counter(), []
    for path in sorted(Path(folder).glob("*.wav")):
        style, number = path.stem.split("-")[1], path.stem.rsplit("-", 1)[1]
        audio = np.concatenate([silence, load16k(path).astype(np.float32) / 32768, silence])
        start = time.perf_counter()
        got = reader.read(audio)
        ms.append((time.perf_counter() - start) * 1000)
        total[style] += 1
        ok[style] += got == number
        wrong[style] += got is not None and got != number
    ms.sort()
    print(folder, f"ok {ok.total()} wrong {wrong.total()} of {total.total()}  p50 {statistics.median(ms):.0f} ms p90 {ms[int(.9 * len(ms))]:.0f} ms",
          dict(ok), flush=True)
