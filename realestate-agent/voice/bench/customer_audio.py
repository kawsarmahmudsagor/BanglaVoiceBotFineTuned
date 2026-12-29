"""Synthesizes the customer's lines for voice_bench with other voices than the agent's (16 kHz mono WAV, cached by text).
    voice/.venv/bin/python -m bench.customer_audio --out /tmp/rebench/customer --voice farhan --model r-30a9e238 --ref "Farhan(short)" --scenarios a,b"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import wave
from pathlib import Path

import numpy as np

SR = 16000
EXTRA = ["উত্তরায় একটা ফ্ল্যাট খুঁজছি।", "দাঁড়ান, আগে বলেন লিফট আছে কি না?", "আমি একটা ফ্ল্যাট খুঁজছি,", "ধানমন্ডিতে, ত্রিশ হাজারের মধ্যে।",
         "গুলশানে ভাড়ার ফ্ল্যাট দেখান।", "আপনাদের অফিস কোথায়?", "হুম", "জি", "আচ্ছা"]
# The number said again when the agent asks for it: in groups, as people do.
NUMBERS = {"01712345678": "শূন্য এক সাত এক দুই, তিন চার পাঁচ, ছয় সাত আট।", "01812345678": "শূন্য এক আট এক দুই, তিন চার পাঁচ, ছয় সাত আট।",
           "01701391398": "শূন্য এক সাত শূন্য এক, তিন নয় এক, তিন নয় আট।"}


def path_for(out: Path, voice: str, text: str) -> Path:
    return out / voice / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")


def load16k(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--voice", required=True, help="folder name")
    ap.add_argument("--scenarios", required=True)
    a = ap.parse_args()
    from scipy.signal import resample_poly

    from bench.scenarios import SCENARIOS
    from reapp.services import agent_config_service
    from revoice.settings_apply import configure_stream, from_config, slot_overrides, synthesize_wav
    from voicebot.bn.speech_text import to_speech
    from voicebot.bn.runs import load_entries
    from voicebot.bn.tts_worker import list_refs
    from voicebot.config import Settings
    from voicebot.tts import make_tts
    from voicebot.web import CATALOG

    env = Settings.load()
    entries = load_entries(CATALOG, env.voice_runs_root)
    entry = next(e for e in entries if e.slug == a.model)
    refs = {r["id"]: r for r in list_refs(entry, entries)}
    rid = next(i for i in refs if Path(i).stem == a.ref)
    s = dataclasses.replace(from_config(agent_config_service.load(), env), tts_model=a.model, tts_ref=rid)
    stream = make_tts(dataclasses.replace(env, **slot_overrides(s)), entry=entry)
    try:
        configure_stream(stream, s, entries)
        want = set(a.scenarios.split(","))
        texts = [t.say for sc in SCENARIOS if sc.name in want for t in sc.turns] + EXTRA + list(NUMBERS.values())
        for text in dict.fromkeys(texts):
            p = path_for(Path(a.out), a.voice, text)
            if p.exists():
                continue
            spoken = to_speech(text)
            if spoken[-1] not in "।?!":
                spoken += "।"
            with wave.open(io.BytesIO(synthesize_wav(stream, spoken, env))) as w:
                pcm = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
                pcm = resample_poly(pcm, SR, w.getframerate())
            loud = np.flatnonzero(np.abs(pcm) > 400)      # cut the clip's own leading and trailing silence
            if len(loud):
                pcm = pcm[max(0, loud[0] - 800): loud[-1] + 320]
            p.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
                w.writeframes(np.clip(pcm, -32768, 32767).astype(np.int16).tobytes())
            print("ok", text)
    finally:
        stream.shutdown()


if __name__ == "__main__":
    main()
