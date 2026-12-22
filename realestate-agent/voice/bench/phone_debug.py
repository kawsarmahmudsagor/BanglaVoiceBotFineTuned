"""What each phone model hears: the benchmark's clips, then the audio the live call actually recorded.
    python -m bench.phone_debug [LIVE_WAV...]"""
import sys
from pathlib import Path

import numpy as np

from bench.customer_audio import NUMBERS, load16k, path_for
from revoice import phone_reader as p

r = p.PhoneReader.load(p.DEFAULT_MODELS)


def show(label, audio):
    texts = [f(audio) for f in r._transcribers]
    print(label, round(len(audio) / 16000, 1), "s rms", round(float(np.sqrt(np.mean(audio ** 2))), 4), "->", r.read(audio))
    for t in texts:
        print("     ", p.read_number(t), p.digit_words(t), t)


pad = np.zeros(8000, np.float32)
for voice in ("farhan", "lina"):
    for number, text in NUMBERS.items():
        clip = load16k(path_for(Path("/tmp/rebench/customer"), voice, text)).astype(np.float32) / 32768
        show(f"clip {voice} {number}", np.concatenate([pad, clip, pad]))
for path in sys.argv[1:]:
    show("live " + Path(path).name, load16k(path).astype(np.float32) / 32768)
