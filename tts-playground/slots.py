"""Model slots for the TTS playground: one worker per slot, loaded with a registry entry, speaking through RealtimeTTS.

No gradio here: tts_ui.py only wires these into the page. A slot reuses its worker while the model family is
unchanged; loading the other family closes the worker (frees its GPU memory) and starts a new one.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

import runlog
from client import WorkerClient, WorkerError, worker_command
from engine import WorkerEngine
from registry import UPLOAD, Entry, Ref, RefUnavailable, fetch_ref, ref_wav
from speak import Speaker, SpeakResult

HISTORY_HEADERS = ["slot", "model", "ref", "chars", "sentences", "first audio ms", "total ms", "audio s", "RTF"]
SENTENCE_HEADERS = ["#", "sentence", "first chunk ms", "synth ms", "audio s", "RTF"]


class NotReady(Exception):
    """Speak refused before any worker call; the message is meant for the user."""


def resolve_ref(choice: str, refs: list[Ref], upload_path: str | None, upload_text: str) -> Ref | None:
    """The reference the user picked: a listed clip by label, or an upload that has a transcript."""
    if choice == UPLOAD:
        text = (upload_text or "").strip()
        return Ref("upload", Path(upload_path), text) if upload_path and text else None
    return next((r for r in refs if r.label == choice), None)


class Slot:
    def __init__(self, name: str, repo: Path, logs: Path,
                 spawn: Callable[[str], WorkerClient] | None = None):
        self.name, self.repo, self.logs = name, Path(repo), Path(logs)
        self._spawn = spawn or (lambda family: WorkerClient(worker_command(family, self.repo),
                                                            self.logs / f"worker-{name}.log"))
        self.entry: Entry | None = None
        self._family: str | None = None
        self._client: WorkerClient | None = None
        self._engine: WorkerEngine | None = None
        self._speaker: Speaker | None = None
        self._run = 0  # id of the current speak; a stale generator's cleanup must not stop a newer one
        self._gpu = "unknown"
        self.status = "Not loaded."

    def _settle(self) -> None:
        """Stop the previous stream and wait for it: TextToAudioStream.stop joins the play thread, which joins the
        synthesis thread, so the engine's in-flight synthesize() has returned and nothing else reads the worker."""
        self._run += 1
        self.stop()

    def load(self, entry: Entry, warm_ref: Ref | None) -> str:
        """Load entry into this slot's worker and warm it up; returns (and keeps) the status line."""
        self.status = self._load(entry, warm_ref)
        return self.status

    def _load(self, entry: Entry, warm_ref: Ref | None) -> str:
        self._settle()
        self.entry = self._engine = self._speaker = None
        if self._client is not None and (self._family != entry.family or not self._client.alive()):
            self._client.close()
            self._client = None
        if self._client is None:
            self._client, self._family = self._spawn(entry.family), entry.family
        client = self._client
        try:
            info = client.load(entry.ckpt)
            warmup_s, warm_err = self._warm_up(client, warm_ref)
        except (WorkerError, OSError) as exc:
            client.close()
            self._client = None
            return f"load failed ({' '.join(client.cmd)}): {exc}"
        self._gpu = info.get("gpu") or "unknown"
        self._engine = WorkerEngine(client)
        self._speaker = Speaker(self._engine, self.logs / "audio")
        self.entry = entry
        runlog.log("load", slot=self.name, label=entry.label, ckpt=entry.ckpt, family=entry.family,
                   load_s=info.get("load_s"), warmup_s=warmup_s, device=info.get("device"),
                   gpu=info.get("gpu"), sample_rate=client.sample_rate, warmup_error=warm_err)
        status = f"loaded {entry.label} on {info.get('gpu')} in {float(info.get('load_s') or 0):.1f}s"
        if warm_err:
            return f"{status}, warm-up failed: {warm_err}"
        if warmup_s is None:
            return f"{status}, warm-up skipped (no reference clip)"
        return f"{status}, warm-up {warmup_s:.1f}s"

    @staticmethod
    def _warm_up(client: WorkerClient, ref: Ref | None) -> tuple[float | None, str | None]:
        """One synth with id 0 (audio discarded) so the first real Speak skips lazy initialisation."""
        if ref is None:
            return None, None
        t0 = time.perf_counter()
        try:
            ref = fetch_ref(ref)
        except RefUnavailable as exc:
            return time.perf_counter() - t0, str(exc)
        error = None
        req = {"op": "synth", "id": 0, "text": "আমি বাংলায় কথা বলি।", "ref_wav": ref_wav(ref),
               "ref_text": ref.text, "seed": 0, "nfe_step": 32}
        for kind, payload in client.synth(req):
            if kind == "J" and payload.get("ev") == "error":
                error = payload.get("message") or "synthesis error"
        return time.perf_counter() - t0, error

    def speak(self, text: str, ref: Ref | None, seed: int, nfe_step: int,
              ab_id: str | None = None) -> Iterator[np.ndarray | SpeakResult]:
        """Yield int16 chunks as they arrive, then one SpeakResult. Closing it early stops the stream."""
        if self.entry is not None and (self._client is None or not self._client.alive()):
            self._unload()
        if self.entry is None:
            raise NotReady("Load a model first.")
        if ref is None:
            raise NotReady("Pick a reference clip, or upload one with its transcript.")
        try:
            ref = fetch_ref(ref)
        except RefUnavailable as exc:
            raise NotReady(str(exc)) from exc
        self._settle()
        run_id, entry, speaker, client = self._run, self.entry, self._speaker, self._client
        self._engine.configure(ref_wav(ref), ref.text, int(seed), int(nfe_step))
        ref_log = "upload" if ref.label == "upload" else "builtin" if ref.builtin else str(ref.wav)
        meta = {"slot": self.name, "label": entry.label, "ckpt": entry.ckpt, "family": entry.family,
                "ref": ref_log, "ref_text": ref.text,
                "seed": int(seed), "nfe_step": int(nfe_step), "gpu": self._gpu}
        if ab_id is not None:
            meta["ab_id"] = ab_id
        run = speaker.run(text, meta)
        finished = False
        try:
            for item in run:
                yield item
            finished = True
        finally:
            if not finished and self._run == run_id:
                speaker.stop()
            run.close()
            if self._client is client and not client.alive():  # killed after a synth timeout or crashed
                self._unload()

    def _unload(self) -> None:
        if self.entry is not None:
            self.status = f"unloaded: the worker for {self.entry.label} exited; Load again"
        self.entry = None

    @property
    def sample_rate(self) -> int | None:
        return self._client.sample_rate if self._client is not None else None

    def stop(self) -> None:
        if self._speaker is not None:
            self._speaker.stop()

    def close(self) -> None:
        self.stop()
        if self._client is not None:
            self._client.close()
        self._client = self._engine = self._speaker = self.entry = None
        self.status = "Not loaded."


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else round(seconds * 1000)


def sentence_rows(res: SpeakResult) -> list[list]:
    return [[i, t.text, _ms(t.first_chunk - t.start) if t.first_chunk is not None else None,
             _ms(t.synth_s), round(t.audio_s, 2), round(t.synth_s / t.audio_s, 3) if t.audio_s else None]
            for i, t in enumerate(res.sentences, 1)]


def history_row(slot: str, model: str, ref: Ref, res: SpeakResult) -> list:
    return [slot, model, ref.label, len(res.text), len(res.sentences),
            None if res.first_audio_ms is None else round(res.first_audio_ms), round(res.total_ms),
            round(res.audio_s, 2), None if res.rtf is None else round(res.rtf, 3)]


def metrics_md(res: SpeakResult) -> str:
    first = "-" if res.first_audio_ms is None else f"{res.first_audio_ms:.0f} ms"
    rtf = "-" if res.rtf is None else f"{res.rtf:.3f}"
    lines = [f"first audio **{first}** · total **{res.total_ms:.0f} ms** · audio {res.audio_s:.2f} s · RTF {rtf}"]
    lines += [f"- error: {e}" for e in res.errors]
    return "\n".join(lines)
