"""Voice benchmark: a simulated browser on the voice service's real WebSocket. It streams 20 ms mic frames in real time,
acknowledges playback like the site does, interrupts, and measures what the caller hears.

    voice/.venv/bin/python -m bench.voice_bench --url ws://127.0.0.1:8031/ws --audio /tmp/rebench/customer --voice farhan \\
        --scenarios happy_rent,noisy_stt --out /tmp/rebench/voice1 [--special] [--parallel 3] [--snr 15]
Latency = from the last speech sample the caller sends to the first audio byte that comes back.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
import unicodedata
import uuid
import wave
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import websockets
from jose import jwt
from sqlalchemy import text as sql

from bench.customer_audio import NUMBERS, load16k, path_for
from bench.scenarios import SCENARIOS
from bench.text_bench import check_turn, outcome, setup_call
from reapp.db.session import SessionLocal

ASKS_PHONE = re.compile(r"(?:মোবাইল|ফোন)?\s*(?:নম্বর|নাম্বার)[^।]*\?")
# scenario -> (index of the turn that gives the number, the number)
REPEAT = {"happy_rent": (6, "01712345678"), "noisy_stt": (8, "01701391398"), "booking_errors": (6, "01812345678")}
FRAME = 320   # 20 ms at 16 kHz


def ticket(channel: str, visitor: str, schedule_id=None) -> str:
    claims = {"aud": "voice", "exp": int(time.time()) + 60, "jti": uuid.uuid4().hex, "channel": channel}
    if channel == "inbound":
        claims["visitor_id"] = visitor
    if schedule_id:
        claims["call_schedule_id"] = str(schedule_id)
    return jwt.encode(claims, os.environ["JWT_SECRET"], algorithm="HS256")


class Caller:
    """One call. mic frames go out in real time; events and audio come in."""

    def __init__(self, url: str, channel="inbound", schedule_id=None, snr: float | None = None):
        self.visitor = str(uuid.uuid4())
        self.url = f"{url}?ticket={ticket(channel, self.visitor, schedule_id)}"
        self.events: list[tuple[float, dict]] = []
        self.audio: list[tuple[float, bytes]] = []
        self.queue = np.zeros(0, np.int16)
        self.speech_end: float | None = None
        self.turn_id = None
        self.acked = None
        self.rate = 24000
        self.play_until = 0.0
        self.closed = None
        self.rng = np.random.default_rng(0)
        self.snr = snr
        self.heard: list[str] = []

    async def __aenter__(self):
        self.t0 = time.perf_counter()
        self.ws = await websockets.connect(self.url, max_size=None)
        self.tasks = [asyncio.create_task(self._recv()), asyncio.create_task(self._mic()), asyncio.create_task(self._ping())]
        await self.send({"type": "start_listening"})
        return self

    async def __aexit__(self, *exc):
        for t in self.tasks:
            t.cancel()
        await self.ws.close()

    async def send(self, cmd: dict) -> None:
        try:
            await self.ws.send(json.dumps(cmd))
        except websockets.ConnectionClosed:
            pass

    async def _ping(self):
        while True:
            await asyncio.sleep(10)
            await self.send({"type": "ping"})

    async def _mic(self):
        due = time.perf_counter()
        while True:
            chunk, self.queue = self.queue[:FRAME], self.queue[FRAME:]
            speaking = len(chunk) > 0
            frame = np.zeros(FRAME, np.float32)
            frame[:len(chunk)] = chunk
            level = 12 if self.snr is None else 2500 / (10 ** (self.snr / 20))   # speech RMS is about 2500
            frame += self.rng.normal(0, level, FRAME)
            try:
                await self.ws.send(np.clip(frame, -32768, 32767).astype(np.int16).tobytes())
            except websockets.ConnectionClosed:
                return
            if speaking and not len(self.queue):
                self.speech_end = time.perf_counter()
            due += FRAME / 16000
            await asyncio.sleep(max(0, due - time.perf_counter()))

    async def _recv(self):
        try:
            async for msg in self.ws:
                now = time.perf_counter()
                if isinstance(msg, bytes):
                    self.audio.append((now, msg))
                    self.play_until = max(self.play_until, now) + len(msg) / 2 / self.rate
                    if self.turn_id is not None and self.acked != self.turn_id:
                        self.acked = self.turn_id
                        await self.send({"type": "playback_started", "turn_id": self.turn_id})
                    continue
                e = json.loads(msg)
                self.events.append((now, e))
                kind = e.get("type")
                if kind == "config" and e.get("output_format"):
                    self.rate = e["output_format"]["sample_rate"]
                elif kind in ("user_transcript", "assistant_start") and e.get("turn_id") is not None:
                    self.turn_id, self.heard = e["turn_id"], []
                elif kind == "assistant_segment":
                    self.heard.append(e["text"].strip())
                elif kind == "barge_in":
                    self.play_until = now
                    await self.send({"type": "playback_cut", "turn_id": e["turn_id"], "heard": " ".join(self.heard)})
        except websockets.ConnectionClosed:
            pass
        self.closed = (time.perf_counter(), self.ws.close_code)

    def say(self, pcm: np.ndarray) -> None:
        self.speech_end = None
        self.queue = np.concatenate([self.queue, pcm])

    def since(self, t: float, kind: str) -> list[tuple[float, dict]]:
        return [(ts, e) for ts, e in self.events if ts >= t and e.get("type") == kind]

    async def wait(self, cond, timeout: float) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if cond():
                return True
            if self.closed:
                return bool(cond())
            await asyncio.sleep(0.01)
        return False

    async def greeting(self) -> dict:
        await self.wait(lambda: self.audio, 30)
        first = self.audio[0][0] - self.t0 if self.audio else None
        await self.wait(lambda: self.since(0, "assistant_done"), 40)
        await self.wait(lambda: time.perf_counter() > self.play_until, 20)
        await asyncio.sleep(0.3)
        return {"first_audio": first, "text": " ".join(e["text"] for _, e in self.since(0, "assistant_segment"))}

    async def turn(self, pcm: np.ndarray, save: Path | None = None, timeout: float = 45) -> dict:
        """Says pcm and waits for the reply to be played out."""
        t = time.perf_counter()
        n = len(self.audio)
        self.say(pcm)
        await self.wait(lambda: self.speech_end is not None, len(pcm) / 16000 + 5)
        end = self.speech_end or time.perf_counter()
        ok = await self.wait(lambda: any(ts >= end for ts, _ in self.audio[n:]), timeout)
        first = next((ts for ts, _ in self.audio[n:] if ts >= end), None) if ok else None
        await self.wait(lambda: self.since(end, "assistant_done"), timeout if ok else 1)
        await self.wait(lambda: time.perf_counter() > self.play_until, 40)
        await asyncio.sleep(0.25)
        mine = [(ts, b) for ts, b in self.audio[n:] if ts >= end]
        out = b"".join(b for _, b in mine)
        if save is not None and out:
            save.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(save), "wb") as w:
                w.setnchannels(1), w.setsampwidth(2), w.setframerate(self.rate)
                w.writeframes(out)
        return {"latency": first - end if first else None, "transcripts": [e["text"] for _, e in self.since(t, "user_transcript")],
                "reply": " ".join(e["text"] for _, e in self.since(end, "assistant_done")),
                "segments": [e["text"] for _, e in self.since(end, "assistant_segment")],
                "audio_s": round(len(out) / 2 / self.rate, 2), "errors": [e for _, e in self.since(t, "error")],
                "wav": str(save) if save else None}


def db_messages(col: str, value: str) -> list[dict]:
    with SessionLocal() as db:
        rows = db.execute(sql("select cast(m.role as text), m.text, m.tool_name, m.tool_args from conversation_messages m join "
                              f"conversations c on c.id=m.conversation_id where c.{col}=:v order by m.seq"), {"v": value}).all()
    return [dict(role=r[0], text=r[1], name=r[2], arguments=r[3] or {}) for r in rows]


def norm(s: str) -> str:
    """Letters, signs and digits only (NFC splits the nukta letters the same way on both sides)."""
    return "".join(c for c in unicodedata.normalize("NFC", s) if unicodedata.category(c)[0] in "LMN")


def cer(ref: str, hyp: str) -> float:
    a, b = norm(ref), norm(hyp)
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[-1] / max(1, len(a))


async def scenario(a, name: str) -> dict:
    s = next(x for x in SCENARIOS if x.name == name)
    started = datetime.now(timezone.utc) - timedelta(seconds=5)
    sid = await asyncio.to_thread(setup_call, s)
    rows = []
    async with Caller(a.url, s.channel, sid, a.snr) as c:
        greet = await c.greeting()
        for i, t in enumerate(s.turns):
            if c.closed:
                break
            r = await c.turn(load16k(path_for(Path(a.audio), a.voice, t.say)), Path(a.out) / f"{name}-{i + 1}.wav")
            r.update(say=t.say, cer=round(cer(t.say, " ".join(r["transcripts"])), 3))
            rows.append(r)
            for again in range(2):   # asked for the number once more: the caller repeats it, digit group by digit group
                if name not in REPEAT or c.closed or i < REPEAT[name][0] or not ASKS_PHONE.search(r["reply"]):
                    break
                extra = await c.turn(load16k(path_for(Path(a.audio), a.voice, NUMBERS[REPEAT[name][1]])))
                r.setdefault("repeats", []).append(extra)
                r["transcripts"] += extra["transcripts"]
                r["reply"] = extra["reply"]
                print(f"   repeats the number: heard «{' | '.join(extra['transcripts'])}» -> {extra['reply'][:110]}", flush=True)
            print(f"[{name} {i + 1}] {r['latency'] and round(r['latency'], 2)}s «{t.say}» heard «{' | '.join(r['transcripts'])}» -> {r['reply'][:110]}",
                  flush=True)
        await c.wait(lambda: c.closed, 3)
        closed = c.closed
    await asyncio.sleep(1.5)
    col, value = ("visitor_id", c.visitor) if s.channel == "inbound" else ("call_schedule_id", str(sid))
    calls: list[list] = []   # the tool rows after each user row
    for m in db_messages(col, value):
        if m["role"] == "user":
            calls.append([])
        elif m["role"] == "tool" and calls:
            calls[-1].append(m)
    k = 0
    for r, t in zip(rows, s.turns):
        mine = [x for group in calls[k:k + len(r["transcripts"])] for x in group]
        k += len(r["transcripts"])
        r["tools"] = [{"name": x["name"], "arguments": x["arguments"]} for x in mine]
        r["problems"] = check_turn(t, r["tools"], r["reply"])
    with SessionLocal() as db:
        client_id = db.execute(sql(f"select client_id from conversations where {col}=:v"), {"v": value}).scalar()
    ctx = outcome(s, SimpleNamespace(client_id=client_id), sid, started)
    return {"scenario": name, "greeting": greet, "turns": rows, "closed": closed[1] if closed else None,
            "final_problems": s.final(ctx) if s.final else []}


async def specials(a) -> dict:
    """Things a scripted chat cannot test: interruption, noise, silence, a pause inside a sentence, backchannels."""
    def clip(text):
        return load16k(path_for(Path(a.audio), a.voice, text))
    out: dict = {}
    async with Caller(a.url) as c:                                          # interruption
        await c.greeting()
        n = len(c.audio)
        c.say(clip("গুলশানে ভাড়ার ফ্ল্যাট দেখান।"))
        await c.wait(lambda: len(c.audio) > n, 30)
        await asyncio.sleep(3.0)
        t = time.perf_counter()
        r = await c.turn(clip("দাঁড়ান, আগে বলেন লিফট আছে কি না?"))
        cut = c.since(t, "barge_in")
        out["barge_in"] = {"fired": bool(cut), "after_s": round(cut[0][0] - t, 2) if cut else None,
                           "transcripts": r["transcripts"], "reply": r["reply"][-200:]}
    async with Caller(a.url) as c:                                          # interrupting the greeting
        await c.wait(lambda: c.audio, 20)
        await asyncio.sleep(1.0)
        t = time.perf_counter()
        r = await c.turn(clip("গুলশানে ভাড়ার ফ্ল্যাট দেখান।"))
        out["barge_greeting"] = {"fired": bool(c.since(t, "barge_in")), "transcripts": r["transcripts"], "reply": r["reply"][-160:]}
    async with Caller(a.url) as c:                                          # noise only, then silence
        await c.greeting()
        t = time.perf_counter()
        noise = (c.rng.normal(0, 1, 16000 * 4) * 1500).astype(np.int16)
        taps = np.zeros(16000 * 4, np.float32)
        for k in range(0, len(taps) - 800, 6000):
            taps[k:k + 800] = c.rng.normal(0, 9000, 800) * np.exp(-np.arange(800) / 120)
        c.say(np.concatenate([noise, np.zeros(16000, np.int16), np.clip(taps, -32768, 32767).astype(np.int16)]))
        await asyncio.sleep(20)
        out["noise_silence"] = {"phantom_turns": [e["text"] for _, e in c.since(t, "user_transcript")]}
    for gap in (0.45, 0.8, 1.2):                                            # a pause inside one sentence
        async with Caller(a.url) as c:
            await c.greeting()
            t = time.perf_counter()
            x = np.concatenate([clip("আমি একটা ফ্ল্যাট খুঁজছি,"), np.zeros(int(gap * 16000), np.int16), clip("ধানমন্ডিতে, ত্রিশ হাজারের মধ্যে।")])
            r = await c.turn(x)
            await asyncio.sleep(1)
            out[f"pause_{gap}"] = {"transcripts": [e["text"] for _, e in c.since(t, "user_transcript")], "reply": r["reply"][-160:],
                                   "latency": r["latency"]}
    async with Caller(a.url) as c:                                          # "hmm" while the agent speaks
        await c.greeting()
        n = len(c.audio)
        c.say(clip("গুলশানে ভাড়ার ফ্ল্যাট দেখান।"))
        await c.wait(lambda: len(c.audio) > n, 30)
        await asyncio.sleep(1.5)
        t = time.perf_counter()
        r = await c.turn(clip("হুম"), timeout=20)
        out["backchannel"] = {"cut": bool(c.since(t, "barge_in")), "transcripts": r["transcripts"], "reply": r["reply"][-160:]}
    return out


async def two_speakers(a) -> dict:
    """Someone else in the room (a.other, a.other_db quieter): not answered and not able to interrupt, unlike the customer."""
    def clip(text, voice=a.voice):
        x = load16k(path_for(Path(a.audio), voice, text))
        return x if voice == a.voice else (x * 10 ** (a.other_db / 20)).astype(np.int16)
    search, short = "গুলশানে ভাড়ার ফ্ল্যাট দেখান।", "দাঁড়ান, আগে বলেন লিফট আছে কি না?"
    out: dict = {}

    async def other(c, text) -> dict:
        t = time.perf_counter()
        c.say(clip(text, a.other))
        await asyncio.sleep(10)
        return {"heard": [(e["text"], e.get("ignored", False)) for _, e in c.since(t, "user_transcript")],
                "answered": bool(c.since(t, "assistant_segment")), "cut": bool(c.since(t, "barge_in"))}

    async with Caller(a.url) as c:
        await c.greeting()
        first = await c.turn(clip(search))
        out["customer"] = {"latency": first["latency"], "transcripts": first["transcripts"], "reply": first["reply"][-120:]}
        out["other_after_reply"] = await other(c, short)
        n = len(c.audio)
        c.say(clip(search))
        await c.wait(lambda: len(c.audio) > n, 30)
        await asyncio.sleep(2.0)
        out["other_interrupts"] = await other(c, short)
        await c.wait(lambda: time.perf_counter() > c.play_until, 40)
        n = len(c.audio)
        c.say(clip(search))
        await c.wait(lambda: len(c.audio) > n, 30)
        await asyncio.sleep(3.0)
        t = time.perf_counter()
        r = await c.turn(clip(short))
        cut = c.since(t, "barge_in")
        out["customer_interrupts"] = {"cut": bool(cut), "after_s": round(cut[0][0] - t, 2) if cut else None,
                                      "transcripts": r["transcripts"], "reply": r["reply"][-120:]}
        out["other_three_in_a_row"] = [await other(c, short) for _ in range(3)]
    return out


async def main_async(a) -> None:
    Path(a.out).mkdir(parents=True, exist_ok=True)
    results = []
    sem = asyncio.Semaphore(a.parallel)

    async def one(n):
        async with sem:
            results.append(await scenario(a, n))
    await asyncio.gather(*(one(n) for n in a.scenarios.split(",") if n))
    turns = [r for s in results for r in s["turns"]]
    lat = sorted(r["latency"] for r in turns if r["latency"])
    summary = {}
    if lat:
        summary = {"turns": len(turns), "no_reply": sum(r["latency"] is None for r in turns),
                   "latency_p50": round(statistics.median(lat), 2), "latency_p90": round(lat[int(0.9 * (len(lat) - 1))], 2),
                   "latency_max": round(lat[-1], 2), "turns_ok": sum(not r["problems"] for r in turns),
                   "goals_ok": sum(not s["final_problems"] for s in results), "calls": len(results),
                   "stt_cer_median": round(statistics.median(r["cer"] for r in turns), 3)}
    out = {"summary": summary, "results": results}
    if a.special:
        out["specials"] = await specials(a)
        print(json.dumps(out["specials"], ensure_ascii=False, indent=1))
    if a.other:
        out["two_speakers"] = await two_speakers(a)
        print(json.dumps(out["two_speakers"], ensure_ascii=False, indent=1))
    (Path(a.out) / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8030/ws")
    ap.add_argument("--audio", required=True)
    ap.add_argument("--voice", required=True)
    ap.add_argument("--scenarios", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--special", action="store_true")
    ap.add_argument("--other", help="a second voice of --audio: the speaker diarization checks")
    ap.add_argument("--other-db", type=float, default=-8.0, help="how much quieter than the customer")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--snr", type=float, default=None)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
