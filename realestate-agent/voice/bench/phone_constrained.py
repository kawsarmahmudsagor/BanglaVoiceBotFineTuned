"""Digit-constrained Whisper decoding of spoken phone numbers: which model and token set reads them best.
    voice/.venv/bin/python -m bench.phone_constrained --out /tmp/rebench/phone name=MODEL_DIR ..."""
import argparse
import re
import time
from pathlib import Path

import torch  # noqa: F401
import ctranslate2
import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

VALID = re.compile(r"01[3-9][0-9]{8}")
TR = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("models", nargs="+")
a = ap.parse_args()
for spec in a.models:
    name, path = spec.split("=")
    m = WhisperModel(path, device="cuda", compute_type="float16")
    tok = m.hf_tokenizer
    size = tok.get_vocab_size()
    eot = tok.token_to_id("<|endoftext|>")
    text = {i: tok.decode([i]) for i in range(eot)}
    ascii_ok = {i for i, t in text.items() if t and re.fullmatch(r"[ ]?[0-9]+", t)}
    raw = {i: tok.id_to_token(i) for i in range(eot)}
    bn_bytes = {t for d in "০১২৩৪৫৬৭৮৯" for t in tok.encode(d, add_special_tokens=False).ids}
    bn_bytes |= {t for d in "০১২৩৪৫৬৭৮৯" for t in tok.encode(" " + d, add_special_tokens=False).ids}
    for allow_name, allow in (("ascii", ascii_ok), ("bengali", bn_bytes)):
        for lang in ("bn", "en"):
            if allow_name == "bengali" and lang == "en":
                continue
            suppress = [i for i in range(size) if i not in allow and i != eot]
            sot = [tok.token_to_id(t) for t in ("<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>")]
            ok, any_ok, wrong, by, ms, ex = 0, 0, 0, {}, [], []
            files = sorted(Path(a.out).glob("*.wav"))[::9]
            for p in files:
                voice, style, num = p.stem.rsplit("-", 2)
                audio = decode_audio(str(p))
                t0 = time.perf_counter()
                f = m.feature_extractor(np.concatenate([audio, np.zeros(480000 - len(audio), np.float32)]))[..., :3000]
                prompt = list(sot)
                if "sentence" in style:
                    head = " আমার নাম সাগর আর ফোন নম্বর হলো" if style.startswith("bn") else " আমার নম্বর"
                    prompt += tok.encode(head, add_special_tokens=False).ids
                r = m.model.generate(ctranslate2.StorageView.from_array(f[None].astype(np.float32)), [prompt], beam_size=10, num_hypotheses=10,
                                     suppress_tokens=suppress, suppress_blank=False, max_length=len(prompt) + 40, return_scores=True)[0]
                ms.append((time.perf_counter() - t0) * 1000)
                hyps = [re.sub("[^0-9]", "", tok.decode(s).translate(TR)) for s in r.sequences_ids]
                pick = next((h for h in hyps if VALID.fullmatch(h)), None)
                hit = pick == num
                ok += hit
                wrong += pick is not None and not hit
                any_ok += num in hyps
                by[style] = by.get(style, 0) + hit
                if not hit and len(ex) < 6:
                    ex.append((p.stem, hyps[:3], pick))
            print(name, allow_name, lang, f"ok {ok}/{len(files)} wrong {wrong} in-10-best {any_ok} ms {np.median(ms):.0f}", by, flush=True)
            for e in ex[:4]:
                print("    ", e)
    del m
