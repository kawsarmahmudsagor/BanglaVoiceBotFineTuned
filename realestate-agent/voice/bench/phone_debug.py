"""What each phone model hears in the voice benchmark's own clips."""
import sys
import time
from pathlib import Path

import numpy as np

from bench.customer_audio import load16k, path_for
from revoice import phone_reader as p

L = ["আমার নাম রহিম উদ্দিন, নম্বর ০১৭১২৩৪৫৬৭৮", "নাম সুমন, ফোন ০১৮১২৩৪৫৬৭", "শূন্য এক আট এক দুই তিন চার পাঁচ ছয় সাত আট",
     "আমার নাম সাগর আর ফোন নম্বর হলো শূন্য এক সাত শূন্য এক তিন নয় এক তিন নয় আট"]
r = p.PhoneReader.load(p.DEFAULT_MODELS)
for voice in ("farhan", "lina"):
    for t in L:
        a = load16k(path_for(Path("/tmp/rebench/customer"), voice, t)).astype(np.float32) / 32768
        a = np.concatenate([np.zeros(8000, np.float32), a, np.zeros(9600, np.float32)])
        s = time.perf_counter()
        texts = [f(a) for f in r._transcribers]
        ms = (time.perf_counter() - s) * 1000
        print(voice, "|", t, round(len(a) / 16000, 1), "s", round(ms), "ms")
        for x in texts:
            print("     ", p.read_number(x), x)
