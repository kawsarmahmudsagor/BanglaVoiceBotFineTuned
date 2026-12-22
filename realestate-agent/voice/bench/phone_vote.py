"""Phone reading from several models' transcripts: each alone, and the cheapest reading of all (agreement wins)."""
import json
import re
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

from bench.spoken import phonetic_mobile

HEAD = re.compile(r"^.*(?:হলো|হল|নম্বর|নমবর|নমবোর|নাম্বার|নম্বার)")
tags = sys.argv[2:]
reads = {}
for tag in tags:
    for v in ("beam5",):
        for r in json.loads(Path(sys.argv[1], f"decode-{tag}.json").read_text(encoding="utf-8"))[v]:
            reads.setdefault(r["f"], {})[tag] = phonetic_mobile(HEAD.sub("", r["text"]), 0.3)
for k in range(1, len(tags) + 1):
    for combo in combinations(tags, k):
        ok = wrong = 0
        by = Counter()
        for f, got in reads.items():
            num, style = f.rsplit("-", 1)[1], f.split("-")[1]
            c = [got[t] for t in combo if got[t][0]]
            votes = Counter(n for n, _ in c)
            pick = max(c, key=lambda x: (votes[x[0]], -x[1]))[0] if c else None
            ok += pick == num
            wrong += pick is not None and pick != num
            by[style] += pick == num
        print("+".join(combo), "ok", ok, "wrong", wrong, "none", len(reads) - ok - wrong, "/", len(reads), dict(by))
