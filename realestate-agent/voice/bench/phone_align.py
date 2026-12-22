"""Scores phonetic_mobile on the transcripts saved by phone_stt decode."""
import json
import re
import sys
from pathlib import Path

from bench.spoken import phonetic_mobile

HEAD = re.compile(r"^.*(?:হলো|হল|নম্বর|নমবর|নমবোর|নাম্বার|নম্বার)")
for tag in sys.argv[2:]:
    data = json.loads(Path(sys.argv[1], f"decode-{tag}.json").read_text(encoding="utf-8"))
    for variant, rows in data.items():
        ex = []
        for cut in (0.2, 0.45):
            ok, wrong, by = 0, 0, {}
            ex = []
            for r in rows:
                num = r["f"].rsplit("-", 1)[1]
                got, c = phonetic_mobile(HEAD.sub("", r["text"]), cut)
                ok += got == num
                wrong += got is not None and got != num
                by[r["style"]] = by.get(r["style"], 0) + (got == num)
                if got != num:
                    ex.append((num, got, round(c, 2), r["text"][:150]))
            print(tag, variant, cut, "ok", ok, "wrong", wrong, "/", len(rows), by)
        if variant == "beam5":
            for e in ex[:12]:
                print("   ", e)
