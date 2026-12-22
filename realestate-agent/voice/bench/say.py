"""Compares spellings of a word in the agent's own voice: synthesizes each line exactly as given (no to_speech) and shows
what several Whisper models hear.
    python -m bench.say --out DIR LINE..."""
import argparse
import dataclasses
import io
import wave
from pathlib import Path

import numpy as np

SR = 16000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="", help="reference clip name; default: the dashboard's")
    ap.add_argument("lines", nargs="+")
    a = ap.parse_args()
    from scipy.signal import resample_poly

    from reapp.services import agent_config_service
    from revoice.phone_reader import DEFAULT_MODELS, _whisper
    from revoice.settings_apply import configure_stream, from_config, slot_overrides, synthesize_wav
    from voicebot.bn.runs import load_entries
    from voicebot.bn.tts_worker import list_refs
    from voicebot.config import Settings
    from voicebot.tts import make_tts
    from voicebot.web import CATALOG

    env = Settings.load()
    entries = load_entries(CATALOG, env.voice_runs_root)
    s = from_config(agent_config_service.load(), env)
    entry = next(e for e in entries if e.slug == s.tts_model)
    if a.ref:
        s = dataclasses.replace(s, tts_ref=next(r["id"] for r in list_refs(entry, entries) if Path(r["id"]).stem == a.ref))
    ears = [_whisper(m, "cuda") for m in (f"{env.voice_runs_root}/{s.stt_model}/export/ct2", *DEFAULT_MODELS)]
    stream = make_tts(dataclasses.replace(env, **slot_overrides(s)), entry=entry)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        configure_stream(stream, s, entries)
        for i, line in enumerate(a.lines, 1):
            wav = synthesize_wav(stream, line, env)
            (out / f"{i:02d}.wav").write_bytes(wav)
            with wave.open(io.BytesIO(wav)) as w:
                pcm = resample_poly(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768, SR, w.getframerate())
            print(f"{i:02d} {line}  ({len(pcm) / SR:.2f} s)", *(f"\n      {ear(pcm.astype(np.float32))}" for ear in ears), flush=True)
    finally:
        stream.shutdown()


if __name__ == "__main__":
    main()
