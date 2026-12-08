"""Fake ElevenLabs server for browser checks: same wire shapes the TTS and Scribe clients parse, no real credits.

Run: python -m ytds.devtools.fake_elevenlabs --port 8799
FAKE_EL_CREDITS (env, read on every request) caps the total characters served; POST /fake/credits {"credits": n}
overrides it at runtime. Text containing FAIL gets a 500."""
from __future__ import annotations

import argparse
import os

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

SR = 24000
CHARACTER_LIMIT = 30018
VOICES = [
    {"voice_id": "fake_lina", "name": "Lina_ATN_news (fake)", "category": "cloned"},
    {"voice_id": "fake_rachel", "name": "Rachel (fake)", "category": "premade"},
]

app = FastAPI(title="Fake ElevenLabs")
_state: dict = {"served": 0, "last_text": "", "credits": None}


def reset() -> None:
    _state.update(served=0, last_text="", credits=None)


def _credits() -> float:
    if _state["credits"] is not None:
        return _state["credits"]
    raw = os.environ.get("FAKE_EL_CREDITS", "").strip()
    return float(raw) if raw else float("inf")


def _tone(seconds: float) -> bytes:
    t = np.arange(int(round(seconds * SR))) / SR
    return (0.3 * 32767 * np.sin(2 * np.pi * 220 * t)).astype("<i2").tobytes()


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"detail": {"status": code, "message": message}}, status_code=status)


@app.get("/v2/voices")
def voices():
    return {"voices": VOICES, "has_more": False}


@app.get("/v1/user/subscription")
def subscription():
    return {"character_limit": CHARACTER_LIMIT, "character_count": _state["served"], "tier": "fake",
            "next_character_count_reset_unix": None}


@app.post("/fake/credits")
async def set_credits(request: Request):
    _state["credits"] = float((await request.json())["credits"])
    return {"credits": _state["credits"]}


@app.post("/v1/text-to-speech/{voice_id}")
async def speak(voice_id: str, request: Request, output_format: str = "pcm_24000"):
    text = str((await request.json()).get("text", ""))
    if "FAIL" in text:
        return _error(500, "fake_failure", "FAIL in text")
    if _state["served"] + len(text) > _credits():
        return _error(402, "quota_exceeded", "This request exceeds your quota (fake).")
    _state["served"] += len(text)
    _state["last_text"] = text
    return Response(_tone(max(0.5, 0.07 * len(text))), media_type="application/octet-stream",
                    headers={"character-cost": str(len(text))})


@app.post("/v1/speech-to-text")
async def transcribe():
    """Words of the last synthesized text, spread evenly over its audio length."""
    text = _state["last_text"]
    words = text.split()
    dur = max(0.5, 0.07 * len(text))
    step = dur / max(len(words), 1)
    return {"language_code": "ben", "text": text,
            "words": [{"type": "word", "text": w, "start": round(i * step, 3), "end": round((i + 1) * step, 3)}
                      for i, w in enumerate(words)]}


if __name__ == "__main__":
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8799)
    args = ap.parse_args()
    print("FAKE ElevenLabs — no real credits used", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
