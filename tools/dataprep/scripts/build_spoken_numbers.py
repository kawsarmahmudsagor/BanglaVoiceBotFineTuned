"""Stage 1 (prep): CSVs of real number clips to score. Stage 2 (texts): sentences to synthesize. Stage 3 (build): the dataset."""
import collections, csv, glob, json, os, random, re, sys
from bn_spoken_numbers import *
import pyarrow.parquet as pq
H = os.path.expanduser("~/stt-numbers"); D = "/srv/mlops/data/datasets/"
SLR = D + "openslr-dataset-4-shards/9cb484b65e6728ba"; CLEAN = "/srv/mlops/import/bengaliai-asr-clean"
KAG = os.path.expanduser("~/.cache/kagglehub/competitions/bengaliai-speech")
OUT = "/srv/mlops/import/bangla_spoken_numbers"
DIG = re.compile("[0-9০-৯]")
wcsv = lambda p, rows, f: (lambda w: (w.writeheader(), w.writerows(rows)))(csv.DictWriter(open(p, "w", encoding="utf-8", newline=""), f, extrasaction="ignore"))
slr = lambda: pq.read_table(SLR + "/manifest.parquet").to_pylist()


def prep():
    rows = [dict(id="slr_" + r["sample_id"], path=SLR + "/files/" + r["file"], text=r["text"], group="slr_" + r["split"]) for r in slr() if DIG.search(r["text"]) and variants(r["text"])]
    used = {a["id"] for a in csv.DictReader(open(os.path.expanduser("~/Projects/BanglaVoiceBotFineTuned/var/dataprep/bengaliai-asr-clean/all.csv")))}
    rows += [dict(id="kag_" + a["id"], path=KAG + "/train_mp3s/" + a["id"] + ".mp3", text=a["sentence"], group="kaggle") for a in csv.DictReader(open(KAG + "/train.csv")) if a["id"] not in used and AMOUNT.search(nfc(a["sentence"]))]
    wcsv(H + "/real.csv", rows, ["id", "path", "text", "group"]); print("real", len(rows))


class Bag:  # every value of 0-99 comes up equally often
    def __init__(s, rng, lo=0, hi=99): s.r, s.lo, s.hi, s.b = rng, lo, hi, []
    def __call__(s):
        if not s.b: s.b = list(range(s.lo, s.hi + 1)); s.r.shuffle(s.b)
        return s.b.pop()


BN = [N[i] for i in range(10)]; EN = [nfc(x) for x in "জিরো ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন এইট নাইন".split()]
MONTH = [nfc(x) for x in "জানুয়ারি ফেব্রুয়ারি মার্চ এপ্রিল মে জুন জুলাই আগস্ট সেপ্টেম্বর অক্টোবর নভেম্বর ডিসেম্বর".split()]
WDAY = nfc("শনিবার রবিবার সোমবার মঙ্গলবার বুধবার বৃহস্পতিবার শুক্রবার").split()
AREA = nfc("গুলশানে,বনানীতে,উত্তরায়,ধানমন্ডিতে,মিরপুরে,বসুন্ধরায়,মোহাম্মদপুরে,বাড্ডায়,নিকেতনে,খিলগাঁওয়ে").split(",")
T = {  # {x} is the number phrase; the last two of each list are kept for the test set
 "rent": ["ভাড়া {x} টাকা।", "আমার বাজেট {x} টাকা।", "{a} {x} টাকার মধ্যে একটা ফ্ল্যাট লাগবে।", "মাসে {x} টাকা পর্যন্ত দিতে পারব।", "ওই যে {x} টাকা, ওইটা দেখতে চাই।", "{x} টাকার বেশি হলে পারব না।", "সার্ভিস চার্জ {x} টাকা।", "ভাড়াটা {x} টাকা হলে নেব।", "{x} টাকায় কি {a} কিছু পাওয়া যাবে?", "অগ্রিম {x} টাকা দিতে হবে।"],
 "sale": ["দাম {x} টাকা।", "আমি {x} টাকার মধ্যে কিনতে চাই।", "{a} {x} টাকায় ফ্ল্যাট আছে?", "ফ্ল্যাটটার দাম {x} টাকা চাচ্ছে।", "{x} টাকার উপরে যাব না।", "বাজেট ধরেন {x} টাকা।", "ব্যাংক লোন লাগবে {x} টাকার।", "{x} টাকা দিলে দেবেন?"],
 "amount": ["মোট {x} টাকা হয়েছে।", "আমি {x} টাকা পাঠিয়েছি।", "ডেলিভারি সহ {x} টাকা।", "{x} টাকা ফেরত পাব।", "জিনিসটা {x} টাকা দিয়ে কিনেছি।", "বিল এসেছে {x} টাকা।", "{x} টাকা কম রাখা যাবে?"],
 "size": ["ফ্ল্যাটটা {x} বর্গফুট।", "{x} স্কয়ার ফিটের একটা ফ্ল্যাট দরকার।", "সাইজ {x} স্কয়ার ফিট হলে ভালো।", "{a} {x} বর্গফুটের বাসা আছে?", "কমপক্ষে {x} বর্গফুট লাগবে।"],
 "year": ["বাড়িটা {x} সালে তৈরি।", "{x} সালের ঘটনা।", "আমার জন্ম {x} সালে।", "{x} সালে আমরা ঢাকায় আসি।", "তিনি {x} সালে মারা যান।", "সেটা ছিল {x} সাল।", "{x} সাল থেকে এখানে আছি।", "কোম্পানিটা {x} সালে শুরু হয়।"],
 "date": ["{x} তারিখে আসব।", "{x} তারিখ সকালে দেখতে চাই।", "আমি {x} তারিখে ফ্রি আছি।", "বুকিংটা {x} তারিখে দেন।", "{x} তারিখে হবে না, পরের দিন দেন।"],
 "time": ["{x} আসব।", "আগামীকাল {x} দেখতে চাই।", "আমাকে {x} কল দিয়েন।", "{x} সময় হবে?", "{w} {x} হলে ভালো হয়।"],
 "count": ["{x} জন মানুষ এসেছিল।", "বাসাটা {x} নম্বর রোডে।", "বাড়ি নম্বর {x}।", "সেক্টর {x}, উত্তরা।", "{x} শতাংশ ছাড় পাব?", "আমার বয়স {x} বছর।", "অর্ডার নম্বর {x}।", "মোট {x}টি আছে।", "{x} দিন সময় লাগবে।", "বাস নম্বর {x}।"],
 "phone": ["{x}।", "আমার নম্বর {x}।", "ফোন নম্বর হলো {x}।", "নম্বরটা লিখেন, {x}।", "আমার নাম {n}, নম্বর {x}।", "জি, {x}।", "হোয়াটসঅ্যাপ নম্বর {x}।", "মোবাইল নম্বর {x}, এই নম্বরে কল দিয়েন।"],
}
T = {k: [nfc(x) for x in v] for k, v in T.items()}
NAME = nfc("সাগর,রহিম উদ্দিন,নাসরিন,তানভীর,ফারহানা,মাহমুদ,সুমাইয়া,আরিফ").split(",")
MIX = {"rent": 750, "sale": 550, "amount": 550, "size": 300, "year": 650, "date": 300, "time": 350, "count": 550, "phone": 700}


def phrase(k, r, b):
    if k == "rent":
        n = r.choice([b() + 1, r.randint(8, 80)]); f = r.random()
        if f < .5: return words(n * 1000)
        if f < .7 and n > 2: return nfc("সাড়ে ") + words(n * 1000)
        return words(n * 1000 + r.choice([500, 500, 200, 300, 800, 700]))
    if k == "sale":
        f = r.random(); c = r.randint(1, 9)
        if f < .3: return N[b() or 50] + " লাখ"
        if f < .65: return N[c] + " কোটি " + N[b() or 20] + " লাখ"
        if f < .8: return nfc(r.choice(["দেড় কোটি", "আড়াই কোটি", "সাড়ে তিন কোটি", "সোয়া কোটি", "পৌনে দুই কোটি", "দেড় লাখ", "আড়াই লাখ", "সাড়ে চার লাখ"]))
        return N[c] + " কোটি"
    if k == "amount":
        h = b(); f = r.random()
        if f < .35: return words(r.randint(1, 9) * 100 + h)
        if f < .5: return hundreds(r.randint(11, 19) * 100 + r.choice([0, 0, 50, h]))
        if f < .9: return words(r.randint(1, 99) * 1000 + r.randint(0, 9) * 100 + r.choice([0, h]))
        return words(r.randint(1, 20) * 100000 + r.randint(0, 99) * 1000)
    if k == "size": n = r.randint(6, 40) * 100 + r.choice([0, 0, 50, b()]); return hundreds(n) if 1100 <= n < 2000 and r.random() < .6 else words(n)
    if k == "year":
        f = r.random()
        if f < .6: return hundreds(1900 + b())
        if f < .75: return hundreds(r.choice([1800, 1700, 1600]) + b())
        return words(2000 + r.randint(0, 35))
    if k == "date":
        d = r.randint(1, 31); return N[d] if r.random() < .4 else N[d] + " " + r.choice(MONTH)
    if k == "time":
        h = r.randint(1, 12); p = r.choice(nfc("সকাল দুপুর বিকেল সন্ধ্যা রাত").split()); f = r.random()
        if f < .45: return p + " " + N[h] + nfc("টায়")
        if f < .65: return p + " " + nfc("সাড়ে ") + N[max(3, h)] + nfc("টায়")
        if f < .8: return p + " " + r.choice(nfc("সোয়া পৌনে").split()) + " " + N[max(2, h)] + nfc("টায়")
        return p + " " + N[h] + "টা " + N[r.randint(1, 59)] + nfc(" মিনিটে")
    if k == "count": return N[b() or 1] if r.random() < .5 else words(r.randint(100, 999))
    num = "01" + r.choice("3456789") + "".join(r.choice("0123456789") for _ in range(8))
    d = [(EN if r.random() < .45 else BN)[0:10]] * 11; w = [d[i][int(c)] for i, c in enumerate(num)]
    if r.random() < .2:
        o, i = w[:3], 3
        while i < 11:
            if i < 10 and num[i] == num[i + 1]: o += [nfc("ডাবল"), w[i]]; i += 2
            else: o.append(w[i]); i += 1
        return " ".join(o)
    cut = r.choice([(5, 8), (5,), (3, 7), (4, 8), (3, 6, 9), ()]); s = ""
    for i, x in enumerate(w): s += ("" if not i else ", " if i in cut else " ") + x
    return s


def texts():
    refs = {"train": [("r-30a9e238", "Farhan(short)"), ("r-30a9e238", "Sonya(short)"), ("r-30a9e238", "Lina(short)"), ("r-aebbf032", "Sonya(salam)"), ("r-aebbf032", "Lina(salam)"), ("r-30a9e238", "Farhan(short)")],
            "test": [("r-30a9e238", "Farhan"), ("r-30a9e238", "Sonya(support)"), ("r-30a9e238", "Lina(take2)")]}
    out, seen = [], set()
    for sp, share, seed in (("test", .08, 11), ("val", .04, 12), ("train", 1, 13)):
        r = random.Random(seed); b = Bag(r)
        for k, n in MIX.items():
            tp = T[k][-2:] if sp == "test" else T[k][:-2]; made = 0
            while made < round(n * share):
                t = canon(r.choice(tp).format(x=phrase(k, r, b), a=r.choice(AREA), w=r.choice(WDAY), n=r.choice(NAME)))
                if t in seen: made += r.random() < .02; continue
                seen.add(t); made += 1
                m, ref = r.choice(refs["test" if sp == "test" else "train"])
                i = "gen_%s_%05d" % (sp, len(out)); out.append(dict(id=i, path=H + "/gen/" + i + ".wav", text=t, group="gen_%s_%s" % (sp, k), model=m, ref=ref, seed=r.randrange(10**6)))
    wcsv(H + "/gen.csv", out, ["id", "path", "text", "group", "model", "ref", "seed"])
    print("gen", len(out), collections.Counter(x["group"].split("_")[1] for x in out)); r = random.Random(1)
    for x in r.sample(out, 24): print("  ", x["group"], x["text"])


def build():
    import numpy as np, soundfile as sf, soxr, shutil
    from concurrent.futures import ThreadPoolExecutor
    from scipy.signal import butter, sosfilt
    rng = random.Random(77); st = collections.Counter()
    load = lambda f: {r["id"]: r for r in map(json.loads, open(f, encoding="utf-8")) if "error" not in r}
    rows, jobs = [], []          # jobs: (src, dst, kind, seed)
    def add(src, name, text, split, channel, kind="link", seed=0):
        rows.append(dict(file="audio/" + name, text=" ".join(canon(text).split()), split=split, channel=channel)); jobs.append((src, OUT + "/audio/" + name, kind, seed))
    # held-out texts first
    S_ = slr(); C = list(csv.DictReader(open(CLEAN + "/metadata.csv", encoding="utf-8")))
    held = {norm(canon(r["text"])) for r in C if r["split"] != "train"} | {norm(canon((variants(r["text"]) or [r["text"]])[0])) for r in S_ if r["split"] != "train"}
    a, b = load(H + "/real.new.jsonl"), load(H + "/real.old.jsonl"); P = {r["id"]: r for r in csv.DictReader(open(H + "/real.csv", encoding="utf-8"))}
    kag = []
    for i, r in a.items():
        v = variants(r["ref"]); c, k = min((cer(x, r["hyp"]), k) for k, x in enumerate(v)); best = min(c, cer_any(v[k], b[i]["hyp"])); g = r["group"]; src = P[i]["path"]; ext = src.rsplit(".", 1)[1]
        if g == "kaggle":
            if best <= .25 and r["dur"] >= 1: kag.append((i, src, v[k]))
            else: st["drop_kaggle_mismatch"] += 1
            continue
        sp = g.split("_")[1]
        if sp == "train" and (best > .3 or norm(v[k]) in held): st["drop_openslr"] += 1; continue
        add(src, "slrnum/" + i + "." + ext, v[k], sp, "numbers_openslr")
        if sp == "train" and best <= .2 and re.search("[0-9]{3}", nfc(r["ref"]).translate(L).replace(",", "")):
            for q in (93, 107): add(src, "slrnum/%s_s%d.flac" % (i, q), v[k], "train", "numbers_openslr", "speed%d" % q)
    rng.shuffle(kag); kag = [x for x in kag if norm(canon(x[2])) not in held]
    for n, (i, src, t) in enumerate(kag):
        sp = "test" if n < 120 else "val" if n < 180 else "train"
        if sp != "train": held.add(norm(canon(t)))
        elif norm(canon(t)) in held: continue
        add(src, "amount/" + i + ".mp3", t, sp, "amounts_bengaliai")
    ga, gb = load(H + "/gen.new.jsonl"), load(H + "/gen.old.jsonl"); gen = list(csv.DictReader(open(H + "/gen.csv", encoding="utf-8")))
    kind_of = {"rent": "gen_money", "sale": "gen_money", "amount": "gen_money", "year": "gen_year", "phone": "gen_phone"}
    for r in sorted(gen, key=lambda r: r["group"].startswith("gen_train")):   # test and val first
        _, sp, k = r["group"].split("_"); i = r["id"]
        if i not in ga: st["gen_missing"] += 1; continue
        c = min(cer(r["text"], ga[i]["hyp"]), cer_any(r["text"], gb[i]["hyp"])); lim = .05 if k == "phone" else .25
        if c > lim: st["drop_gen_" + k] += 1; continue
        t = norm(r["text"])
        if sp == "train" and t in held: st["drop_gen_dup"] += 1; continue
        if sp != "train": held.add(t)
        add(r["path"], "gen/" + i + ".flac", r["text"], sp, kind_of.get(k, "gen_other"), "aug" if rng.random() < .6 else "conv", rng.randrange(10**6))
    # ordinary speech, so nothing else is forgotten
    clean_name = lambda r: "bengaliai/" + r["file"].replace("audio/", "").replace("/", "_")
    ctr = [r for r in C if r["split"] == "train" and norm(canon(r["text"])) not in held]
    amt = [r for r in ctr if AMOUNT.search(nfc(r["text"]))]; ids = {r["file"] for r in amt}
    lng = [r for r in ctr if "/long/" in r["file"] and r["file"] not in ids]; sh = [r for r in ctr if "/long/" not in r["file"] and r["file"] not in ids]
    for r in amt: add(CLEAN + "/" + r["file"], clean_name(r), r["text"], "train", "amounts_bengaliai")
    for r in rng.sample(lng, 1500) + rng.sample(sh, 11000): add(CLEAN + "/" + r["file"], clean_name(r), r["text"], "train", "plain_bengaliai")
    for sp, n in (("test", 1000), ("val", 250)):
        for r in rng.sample([r for r in C if r["split"] == sp], n): add(CLEAN + "/" + r["file"], clean_name(r), r["text"], sp, "plain_bengaliai")
    for sp, n in (("train", 12500), ("test", 1000), ("val", 250)):
        pool = [r for r in S_ if r["split"] == sp and not DIG.search(r["text"]) and not re.search("[A-Za-z]", r["text"]) and r["duration_s"] >= .8 and (sp != "train" or norm(canon(r["text"])) not in held)]
        for r in rng.sample(pool, n): add(SLR + "/files/" + r["file"], "openslr/" + r["sample_id"] + ".flac", r["text"], sp, "plain_openslr")
    assert len({r["file"] for r in rows}) == len(rows); assert not any(DIG.search(r["text"]) for r in rows), [r for r in rows if DIG.search(r["text"])][:3]
    tr = {norm(r["text"]) for r in rows if r["split"] == "train"}; assert not tr & {norm(r["text"]) for r in rows if r["split"] != "train"}, "text leak"

    def do(j):
        src, dst, kind, seed = j; os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst): return
        if kind == "link":
            try: os.link(src, dst)
            except OSError: shutil.copy2(src, dst)
            return
        x, sr = sf.read(src, dtype="float32", always_2d=True); x = x.mean(1)
        if kind.startswith("speed"): y = soxr.resample(x, sr * int(kind[5:]) / 100, 16000)
        else:
            y = x if sr == 16000 else soxr.resample(x, sr, 16000)
            if kind == "aug":     # phone band, room noise and level of a real call
                g = np.random.default_rng(seed)
                if g.random() < .5: y = sosfilt(butter(4, [280, 3400], "bandpass", fs=16000, output="sos"), y)
                rms = float(np.sqrt(np.mean(y ** 2))) + 1e-6
                if g.random() < .8:
                    w = g.standard_normal(len(y)); w = sosfilt(butter(1, g.uniform(500, 4000), "lowpass", fs=16000, output="sos"), w); w /= np.sqrt(np.mean(w ** 2)) + 1e-9
                    y = y + w * rms * 10 ** (-g.uniform(12, 32) / 20)
                y = y * 10 ** (-g.uniform(0, 12) / 20)
        sf.write(dst, np.clip(y, -1, 1).astype(np.float32), 16000, subtype="PCM_16")
    with ThreadPoolExecutor(12) as ex: list(ex.map(do, jobs))
    wcsv(OUT + "/metadata.csv", rows, ["file", "text", "split", "channel"])
    cnt = collections.Counter((r["split"], r["channel"]) for r in rows)
    stats = {"counts": {"/".join(k): v for k, v in sorted(cnt.items())}, "dropped": dict(st)}
    json.dump({"task": "asr", "commercial_ok": False, "source": "OpenSLR 53, Kaggle bengaliai-speech, own F5 voices (r-30a9e238, r-aebbf032)",
               "rules": "all numbers as spoken words, one spelling per number word; spoken form chosen by match with r-4ee91386; kept by best CER of r-4ee91386 / r-5af3e11f: OpenSLR .30, Bengali.AI .25, generated .25, generated phone .05",
               "stats": stats}, open(OUT + "/curation.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1)); print("total", len(rows), collections.Counter(r["split"] for r in rows)); print("BUILD_DONE")


if __name__ == "__main__": {"prep": prep, "texts": texts, "build": build}[sys.argv[1]]()
