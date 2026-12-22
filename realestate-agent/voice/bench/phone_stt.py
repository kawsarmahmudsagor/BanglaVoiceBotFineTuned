"""Phone-number STT check: synthesizes spoken numbers in several styles and decodes them with Whisper option variants.
    voice/.venv/bin/python -m bench.phone_stt synth|decode --out DIR [--model CT2_DIR]"""
from __future__ import annotations

import argparse
import dataclasses
import io
import json
import random
import wave
from pathlib import Path

import numpy as np

EN = "জিরো ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন এইট নাইন".split()
BN = "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয়".split()


def numbers(n: int = 6, seed: int = 7) -> list[str]:
    rng = random.Random(seed)
    return ["01712345678"] + ["01" + rng.choice("3456789") + "".join(rng.choice("0123456789") for _ in range(8)) for _ in range(n - 1)]


def styles(num: str) -> dict[str, str]:
    en, bn = [EN[int(c)] for c in num], [BN[int(c)] for c in num]
    def groups(w, s): return s.join(" ".join(x) for x in (w[:5], w[5:8], w[8:]))
    return {"en": " ".join(en) + "।", "bn": " ".join(bn) + "।", "en_groups": groups(en, ", ") + "।", "bn_groups": groups(bn, ", ") + "।",
            "bn_sentence": "আমার নাম সাগর, আর ফোন নম্বর হলো " + groups(bn, ", ") + "।", "en_sentence": "আমার নম্বর " + groups(en, ", ") + "।"}


VOICES = {"sonya": ("r-30a9e238", "Sonya(short)"), "farhan": ("r-30a9e238", "Farhan(short)"), "lina": ("r-aebbf032", "Lina(salam)")}


def synth(out: Path, nums: list[str]) -> None:
    from scipy.signal import resample_poly

    from reapp.services import agent_config_service
    from revoice.settings_apply import configure_stream, from_config, slot_overrides, synthesize_wav
    from voicebot.bn.runs import load_entries
    from voicebot.bn.tts_worker import list_refs
    from voicebot.config import Settings
    from voicebot.tts import make_tts
    from voicebot.web import CATALOG
    env = Settings.load()
    entries = load_entries(CATALOG, env.voice_runs_root)
    for voice, (model, ref) in VOICES.items():
        entry = next(e for e in entries if e.slug == model)
        rid = next(r["id"] for r in list_refs(entry, entries) if Path(r["id"]).stem == ref)
        s = dataclasses.replace(from_config(agent_config_service.load(), env), tts_model=model, tts_ref=rid)
        stream = make_tts(dataclasses.replace(env, **slot_overrides(s)), entry=entry)
        configure_stream(stream, s, entries)
        for num in nums:
            for style, text in styles(num).items():
                with wave.open(io.BytesIO(synthesize_wav(stream, text, env))) as w:
                    pcm = resample_poly(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32), 16000, w.getframerate())
                p = out / f"{voice}-{style}-{num}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(p), "wb") as w:
                    w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
                    w.writeframes(np.clip(pcm, -32768, 32767).astype(np.int16).tobytes())
        stream.shutdown()


VARIANTS = {
    "beam5": {"beam_size": 5}, "beam1": {"beam_size": 1},
    "prompt_digits": {"beam_size": 5, "initial_prompt": "আমার ফোন নম্বর ০১৭১১২২৩৩৪৪, ০১৯৮৭৬৫৪৩২১।"},
    "hotwords": {"beam_size": 5, "hotwords": "শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় জিরো ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন এইট নাইন"},
    "norep": {"beam_size": 5, "without_timestamps": True, "condition_on_previous_text": False, "temperature": 0.0, "compression_ratio_threshold": None,
              "log_prob_threshold": None, "no_speech_threshold": None},
}


def decode(out: Path, model: str, tag: str) -> None:
    import torch  # noqa: F401  the venv's cuBLAS first
    from faster_whisper import WhisperModel

    from reapp.services.phone_numbers import normalize_bd_mobile
    from bench.spoken import digits_of
    m = WhisperModel(model, device="cuda", compute_type="float16")
    res = {}
    for name, opts in VARIANTS.items():
        rows = []
        for p in sorted(out.glob("*.wav")):
            voice, style, num = p.stem.rsplit("-", 2)
            seg, _ = m.transcribe(str(p), language="bn", **opts)
            text = " ".join(s.text.strip() for s in seg)
            rows.append({"f": p.stem, "style": style, "text": text, "digits": digits_of(text), "ok": digits_of(text) == num})
        res[name] = rows
        by = {}
        for r in rows:
            by.setdefault(r["style"], []).append(r["ok"])
        print(tag, name, sum(r["ok"] for r in rows), "/", len(rows), {k: sum(v) for k, v in by.items()}, flush=True)
    (out / f"decode-{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in res["beam5"][:14]:
        print(" ", r["f"], "|", r["text"], "|", r["digits"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--tag", default="m")
    ap.add_argument("--n", type=int, default=9)
    ap.add_argument("--seed", type=int, default=99)
    a = ap.parse_args()
    synth(Path(a.out), numbers(a.n, a.seed)[1:]) if a.cmd == "synth" else decode(Path(a.out), a.model, a.tag)
