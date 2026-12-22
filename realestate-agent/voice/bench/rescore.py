"""Applies one set of corrections to saved text_bench results, so runs made before a harness fix compare fairly:
bookings are counted from the conversation's own tool calls, calendar dates are not "ungrounded numbers", and a call that
the farewell rule ended counts as ended.
    python -m bench.rescore RUN.json..."""
import json
import re
import sys

from bench.text_bench import summary

FAREWELL = re.compile(r"ভালো থাকবেন|ভাল থাকবেন|আল্লাহ হাফেজ")

for path in sys.argv[1:]:
    data = json.load(open(path, encoding="utf-8"))
    hangs_up = "new" in path
    for r in data["results"]:
        made = sum(x["name"] == "book_appointment" and not x["error"] for t in r["turns"] for x in t["tools"])
        kept = []
        for p in r["final_problems"]:
            m = re.match(r"(\d+) bookings, expected (\d+)", p)
            if (m and made == int(m[2])) or (r["scenario"] == "cold_not_interested" and p == "call ended after turn 2 of 3"):
                continue
            kept.append(p)
        r["final_problems"] = kept
        for t in r["turns"]:
            t["problems"] = [p for p in t["problems"]
                             if not (m := re.match(r"ungrounded number: \[(\d+)\.0\]$", p)) or int(m[1]) > 31
                             or not re.search("ডিসেম্বর|জানুয়ারি|জানুয়ারি", t["reply"])]
            if hangs_up and FAREWELL.search(t["reply"]) and "?" not in t["reply"]:
                t["problems"] = [p for p in t["problems"] if not p.startswith("tool end_call not called")]
    print(path.rsplit("/", 1)[-1], json.dumps(summary(data["results"])))
    by = {}
    for r in data["results"]:
        by.setdefault(r["scenario"], []).append((sum(not t["problems"] for t in r["turns"]), len(r["turns"]), not r["final_problems"]))
    print("   ", by)
