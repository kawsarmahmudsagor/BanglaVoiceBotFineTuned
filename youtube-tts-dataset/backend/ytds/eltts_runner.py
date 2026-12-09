"""Stages of an ElevenLabs TTS batch (spec 2026-12-08 §4): parse, generate, prepare, check, transliterate, plus
batch start/resume and regenerating one clip. Mixed into JobRunner, whose scheduling, stage marks and progress
events they use.

Per-batch files live under video_dir(data_dir, dataset, batch):
  sheet.xlsx | transcript.txt            the uploaded sheet or transcript (videos.source sheet | transcript)
  tts/<conv>_<turn>_t<take>.<pcm|mp3>    what ElevenLabs returned (takes.raw_file, relative to the batch folder)
  clips/<conv>_<turn>_t<take>.wav        the prepared take, 24 kHz mono (takes.wav_file, relative)

Credits: a line is "pending" until it has a take, and that is read from the database, so a restart never sends
a line twice. Every take records its characters, and chars_used is saved after every line; at the start of
generate it is raised to at least the sum of the batch's takes, so a crash between the two writes loses no spend.
"""
from __future__ import annotations

import io
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from .pipeline.audio16k import SR as SR_16K, load_16k
from .pipeline.elevenlabs import ElevenLabsExhausted, ElevenLabsFailed
from .pipeline.eltts import TtsClient, TtsFailed, TtsKeyRejected, TtsMaybeCharged, TtsOutOfCredits
from .pipeline.sheet import dedupe_key, parse_sheet
from .pipeline.transcript import parse_transcript
from .pipeline.ttscheck import MISMATCH_CER, best_cer
from .pipeline.ttsprep import MIN_CLIP_S, prepare_take

TTS_WORKERS = 2  # ElevenLabs requests at a time (Starter allows 3)
DEFAULT_STABILITY = 0.5
RESUME_STAGES = ("generate", "prepare", "check", "transliterate")
EXT = {"pcm_24000": "pcm", "mp3_44100_128": "mp3"}


class BatchPaused(Exception):
    """The batch stops without failing: reason "cap" (credit cap reached), "credits" or "key"."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def safe(name: str) -> str:
    return re.sub(r"[^\w\-]", "_", str(name))


def take_stem(clip: dict, take: int) -> str:
    """File name of a take; idx (unique in the batch) first, since safe() can map two sheet names to one."""
    return f"{clip['idx']:04d}_{safe(clip['conv'])}_{clip['turn']}_t{take}"


def _heard(words: list[dict]) -> str:
    return " ".join(t for t in (str(w.get("text", "")).strip() for w in words) if t)


def _close(client) -> None:
    close = getattr(client, "close", None)
    if close is not None:
        close()


class ElevenLabsStages:
    """Needs from JobRunner: store, settings, stages, llm, eleven, _tts_factory, _lock, _cancel, _video,
    _progress, _publish, enqueue, _guarded."""

    # --- batch control
    def start_batch(self, ds: str, vid: str) -> None:
        """Queue the batch (after the API set its credit cap and stability)."""
        with self._lock:
            self._cancel.discard((ds, vid))
        self.store.update_video(ds, vid, status="queued", pause_reason=None, error=None)
        self.enqueue(ds)

    def resume_batch(self, ds: str, vid: str, credit_cap: int | None) -> None:
        """Run again from generate (only lines without a take are sent), optionally with a new cap."""
        if credit_cap is not None:
            self.store.update_video(ds, vid, credit_cap=credit_cap)
        for stage in RESUME_STAGES:
            self.store.mark_stage(ds, vid, stage, False)
        self.start_batch(ds, vid)

    def finish_batch(self, ds: str, vid: str) -> int:
        """A paused batch stops generating: its lines without a take become skipped_cap (not duplicates, so a
        later sheet can still generate them; they never reach review), generate is marked done, and the batch
        runs prepare, check and transliterate on what exists. Returns the number of lines left out."""
        left = 0
        for c in self.store.clips(ds, video_id=vid):
            if c["gen_state"] != "pending":
                continue
            if self.store.takes(ds, c["id"]):  # paid for before a restart: it is generated
                self.store.update_clip(ds, c["id"], gen_state="done", gen_error=None)
            else:
                self.store.update_clip(ds, c["id"], gen_state="skipped_cap")
                left += 1
        self.store.mark_stage(ds, vid, "generate", True)
        for stage in RESUME_STAGES[1:]:
            self.store.mark_stage(ds, vid, stage, False)
        self.start_batch(ds, vid)
        return left

    def _regen_lock(self, ds: str, vid: str) -> threading.Lock:
        """One regeneration at a time per batch (chars_used and take numbers are read, then written)."""
        with self._lock:
            return self._regen_locks.setdefault((ds, vid), threading.Lock())

    def _after_parse(self, ds: str, vid: str) -> None:
        """A batch without a credit cap waits for the user to start it."""
        v = self._video(ds, vid)
        if v is not None and v.get("credit_cap") is None and v["status"] in ("queued", "running"):
            self.store.update_video(ds, vid, status="awaiting_cut")
            self._publish(type="awaiting_cut", dataset_id=ds, video_id=vid)

    def _finalize_batch(self, ds: str, vid: str) -> None:
        self.store.update_video(ds, vid, status="done", warning=None)
        self._publish(type="video_done", dataset_id=ds, video_id=vid, message=None)

    # --- helpers
    def _batch_dir(self, ds: str, vid: str) -> Path:
        from .runner import video_dir

        return video_dir(self.settings.data_dir, ds, vid)

    def _done_keys(self, ds: str, vid: str) -> set[str]:
        """Dedupe keys of lines already generated in the dataset's other batches."""
        return {dedupe_key(c["text_src"]) for c in self.store.clips(ds)
                if c["video_id"] != vid and c["gen_state"] == "done" and c["text_src"]}

    def _speak(self, tts, ds: str, clip: dict, v: dict):
        """One speak call for the clip's line, with a new random seed. Returns (result, seed)."""
        d = self.store.get_dataset(ds)
        seed = random.randrange(2**31)
        stability = v.get("stability")
        res = tts.speak(clip["text_src"], voice_id=d["voice_id"], model_id=d["tts_model"], seed=seed,
                        stability=DEFAULT_STABILITY if stability is None else stability,
                        context=clip.get("context_prev"))
        return res, seed

    def _save_take(self, ds: str, vid: str, clip: dict, res, seed: int) -> int:
        """Write the raw audio and record the take (with its characters). Returns its number."""
        n = max((t["take"] for t in self.store.takes(ds, clip["id"])), default=0) + 1
        rel = f"tts/{take_stem(clip, n)}.{EXT.get(res.fmt, 'bin')}"
        path = self._batch_dir(ds, vid) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(res.audio)
        return self.store.add_take(ds, clip["id"], seed=seed, raw_file=rel, fmt=res.fmt, chars=res.cost)

    def _prepare_one(self, ds: str, vid: str, clip: dict, take: dict) -> dict:
        """Prepare a take into its wav; returns the clip fields it decides (end_s, and a drop when too short)."""
        raw = (self._batch_dir(ds, vid) / take["raw_file"]).read_bytes()
        rel = f"clips/{take_stem(clip, take['take'])}.wav"
        try:
            secs = prepare_take(raw, take["fmt"], self._batch_dir(ds, vid) / rel)
        except ValueError:
            return {"start_s": 0.0, "end_s": 0.0, "status": "dropped", "drop_reason": "length",
                    "gen_error": "no speech"}
        self.store.update_take(ds, clip["id"], take["take"], wav_file=rel)
        if secs < MIN_CLIP_S:
            return {"start_s": 0.0, "end_s": secs, "status": "dropped", "drop_reason": "length"}
        return {"start_s": 0.0, "end_s": secs, "drop_reason": None}

    def _check_one(self, ds: str, vid: str, clip: dict, take: dict) -> dict:
        """Scribe check of the take; returns the clip fields. ElevenLabsExhausted propagates."""
        try:
            audio = load_16k(self._batch_dir(ds, vid) / take["wav_file"])
            buf = io.BytesIO()
            sf.write(buf, audio, SR_16K, format="FLAC")
            heard = _heard(self.eleven.transcribe(buf.getvalue()))
        except ElevenLabsFailed:
            return {"checked": 0, "flag": "not_checked", "status": "needs_review"}
        cer = best_cer(heard, clip["text_src"], clip.get("text_auto"))
        self.store.update_take(ds, clip["id"], take["take"], scribe_text=heard, cer=cer)
        bad = cer > MISMATCH_CER
        return {"text_a": heard, "cer": cer, "checked": 1, "flag": "mismatch" if bad else None,
                "status": "flagged" if bad else "needs_review"}

    # --- stages
    def _stage_parse(self, ds: str, vid: str) -> None:
        """One clip per line on the batch's side; repeats of a line already generated in another batch of the
        dataset, or of an earlier line of this batch, are skipped_dup. A SheetError fails the stage."""
        v = self._video(ds, vid)
        if v.get("source") == "transcript":
            rows = parse_transcript(self._batch_dir(ds, vid) / "transcript.txt", conv=v.get("title") or vid)
        else:
            rows = parse_sheet(self._batch_dir(ds, vid) / "sheet.xlsx", v.get("side") or "seller")
        seen = self._done_keys(ds, vid)
        clips = []
        for i, r in enumerate(rows):
            state = r["gen_state"]
            key = dedupe_key(r["text_src"])
            if state == "pending" and key in seen:
                state = "skipped_dup"
            seen.add(key)
            clips.append({"id": f"{vid}_{i:04d}", "idx": i, "status": None, "start_s": 0.0, "end_s": 0.0,
                          "text_src": r["text_src"], "context_prev": r["context_prev"], "conv": r["conv"],
                          "turn": r["turn"], "gen_state": state})
        self.store.replace_clips(ds, vid, clips)

    def _stage_generate(self, ds: str, vid: str) -> None:
        """Send the pending lines in order, two at a time, until the credit cap; see the module docstring."""
        v = self._video(ds, vid)
        cap = v.get("credit_cap")
        if cap is None:
            raise BatchPaused("cap")
        clips = self.store.clips(ds, video_id=vid)
        spent = 0
        for c in clips:
            takes = self.store.takes(ds, c["id"])
            spent += sum(t["chars"] or 0 for t in takes)
            if c["gen_state"] == "pending" and takes:  # paid for before a restart: never sent again
                self.store.update_clip(ds, c["id"], gen_state="done", gen_error=None)
                c["gen_state"] = "done"
        lock = threading.Lock()
        st = {"used": max(v.get("chars_used") or 0, spent), "reserved": 0,
              "done": sum(c["gen_state"] == "done" for c in clips)}
        self.store.update_video(ds, vid, chars_used=st["used"])
        total = sum(c["gen_state"] in ("pending", "done", "failed") for c in clips)
        cb = self._progress(ds, vid, "generate")
        stop = threading.Event()
        paused: list[Exception] = []
        errors: list[Exception] = []
        slots = threading.Semaphore(TTS_WORKERS)

        def report() -> None:
            try:
                cb(st["done"], total, chars_used=st["used"], credit_cap=cap)
            except Exception:  # StageCancelled: the user stopped the batch
                stop.set()

        def work(clip: dict, n: int) -> None:
            reserved = True
            try:
                try:
                    res, seed = self._speak(tts, ds, clip, v)
                except (TtsOutOfCredits, TtsKeyRejected) as e:
                    paused.append(e)
                    stop.set()
                    return
                except TtsMaybeCharged as e:  # sent but no answer: maybe billed, so it counts as spent
                    with lock:
                        st["reserved"] -= n
                        reserved = False
                        st["used"] += n
                        self.store.update_video(ds, vid, chars_used=st["used"])
                    self.store.update_clip(ds, clip["id"], gen_state="failed", gen_error=str(e))
                    return
                except TtsFailed as e:
                    self.store.update_clip(ds, clip["id"], gen_state="failed", gen_error=str(e))
                    return
                try:
                    self._save_take(ds, vid, clip, res, seed)  # the take records the spend too
                finally:  # the reservation becomes the real cost in one step, even when saving failed
                    with lock:
                        st["reserved"] -= n
                        reserved = False
                        st["used"] += res.cost
                        self.store.update_video(ds, vid, chars_used=st["used"])
                self.store.update_clip(ds, clip["id"], gen_state="done", gen_error=None)
                with lock:
                    st["done"] += 1
                    report()
            except Exception as e:  # an unexpected error fails the stage once the in-flight lines finish
                errors.append(e)
                stop.set()
            finally:
                if reserved:
                    with lock:
                        st["reserved"] -= n
                slots.release()

        capped = False
        tts = self._tts_factory()
        try:
            report()
            with ThreadPoolExecutor(max_workers=TTS_WORKERS, thread_name_prefix="ytds-tts") as pool:
                for c in clips:
                    if c["gen_state"] != "pending":
                        continue
                    slots.acquire()
                    if stop.is_set() or self._cancelled(ds, vid):
                        slots.release()
                        break
                    if dedupe_key(c["text_src"]) in self._done_keys(ds, vid):  # e.g. a pilot run after parse
                        self.store.update_clip(ds, c["id"], gen_state="skipped_dup")
                        slots.release()
                        total -= 1
                        continue
                    n = len(c["text_src"])
                    with lock:
                        if st["used"] + st["reserved"] + n > cap:
                            capped = True
                        else:
                            st["reserved"] += n
                    if capped:
                        slots.release()
                        break
                    pool.submit(work, c, n)
        finally:
            _close(tts)
        if errors:
            raise errors[0]
        if paused:
            raise BatchPaused("credits" if any(isinstance(e, TtsOutOfCredits) for e in paused) else "key")
        if capped:
            raise BatchPaused("cap")

    def _stage_prepare(self, ds: str, vid: str) -> None:
        """Chosen takes not prepared yet: trimmed wav with the 0.3 s end pause; under 1 s is dropped."""
        todo = []
        for c in self.store.clips(ds, video_id=vid):
            t = self.store.chosen_take(ds, c["id"])
            if t is not None and t["wav_file"] is None and c["gen_state"] == "done":
                todo.append((c, t))
        cb = self._progress(ds, vid, "prepare")
        for i, (c, t) in enumerate(todo, 1):
            self.store.update_clip(ds, c["id"], **self._prepare_one(ds, vid, c, t))
            cb(i, len(todo))

    def _stage_check(self, ds: str, vid: str) -> None:
        """Scribe check of prepared, live clips whose chosen take was not checked yet. When every key is out of
        credits, the rest stay not_checked and the stage still completes."""
        todo = []
        for c in self.store.clips(ds, video_id=vid):
            if c["status"] == "dropped":
                continue
            t = self.store.chosen_take(ds, c["id"])
            if t is not None and t["wav_file"] is not None and t["cer"] is None:
                todo.append((c, t))
        cb = self._progress(ds, vid, "check")
        exhausted = False
        for i, (c, t) in enumerate(todo, 1):
            fields = {"checked": 0, "flag": "not_checked", "status": "needs_review"}
            if not exhausted:
                try:
                    fields = self._check_one(ds, vid, c, t)
                except ElevenLabsExhausted:
                    exhausted = True
            self.store.update_clip(ds, c["id"], **fields)
            cb(i, len(todo))

    def _stage_transliterate(self, ds: str, vid: str) -> None:
        """text_auto = the line with Latin words in Bangla script (LLM); text_final takes it only where the
        reviewer has not written one. Checked clips are scored again against text_auto as well (Scribe writes
        English words in either script): cer is the lower of the two, and flag and status follow it (a reviewed
        clip keeps its status). A guard refusal flags script_guard only where no other flag is set."""
        clips = [c for c in self.store.clips(ds, video_id=vid) if c["text_src"]]
        if not clips:
            return
        res = self.stages.transliterate([c["text_src"] for c in clips], self.llm,
                                        self._progress(ds, vid, "transliterate"))
        for c, (text, failed) in zip(clips, res):
            fields = {"text_auto": text}
            if c["text_final"] is None:
                fields["text_final"] = text
            flag = c["flag"]
            t = self.store.chosen_take(ds, c["id"]) if c["status"] != "dropped" else None
            if t is not None and t["scribe_text"] is not None and t["cer"] is not None:
                cer = best_cer(t["scribe_text"], c["text_src"], text)
                bad = cer > MISMATCH_CER
                self.store.update_take(ds, c["id"], t["take"], cer=cer)
                fields["cer"] = cer
                flag = "mismatch" if bad else (None if flag == "mismatch" else flag)
                if c["status"] in ("needs_review", "flagged"):
                    fields["status"] = "flagged" if bad else "needs_review"
            if failed and flag is None:
                flag = "script_guard"
            fields["flag"] = flag
            self.store.update_clip(ds, c["id"], **fields)

    # --- one clip
    def regenerate_clip(self, ds: str, clip_id: str, reset_text: bool) -> dict:
        """A new take of one line (new seed): speak, prepare, check; the clip follows the new take. Runs in the
        caller's thread, one at a time per batch. Credit, key and request errors propagate before anything is
        written, except that a request that may have been billed (TtsMaybeCharged) adds its characters to
        chars_used first."""
        clip = self.store.get_clip(ds, clip_id)
        if clip is None or not clip.get("text_src"):
            raise ValueError(f"{clip_id} is not a generated clip")
        vid = clip["video_id"]
        out: dict = {}

        def run() -> None:
            nonlocal clip
            clip = self.store.get_clip(ds, clip_id)  # read again under the lock
            v = self._video(ds, vid)
            tts = self._tts_factory()
            try:
                res, seed = self._speak(tts, ds, clip, v)
            except TtsMaybeCharged:
                fresh = self._video(ds, vid)
                self.store.update_video(ds, vid, chars_used=(fresh.get("chars_used") or 0) + len(clip["text_src"]))
                raise
            finally:
                _close(tts)
            try:
                self._save_take(ds, vid, clip, res, seed)
            finally:  # the spend is recorded even when saving failed
                fresh = self._video(ds, vid)
                self.store.update_video(ds, vid, chars_used=(fresh.get("chars_used") or 0) + res.cost)
            take = self.store.chosen_take(ds, clip_id)
            fields = {"gen_state": "done", "gen_error": None, "text_a": None, "cer": None,
                      "cut_from_start_s": None, "cut_from_end_s": None, "cut_from_text": None}
            fields.update(self._prepare_one(ds, vid, clip, take))
            if fields.get("status") != "dropped":
                take = self.store.chosen_take(ds, clip_id)
                try:
                    fields.update(self._check_one(ds, vid, clip, take))
                except ElevenLabsExhausted:
                    fields.update(checked=0, flag="not_checked", status="needs_review")
                if fields["flag"] is None and clip.get("flag") == "script_guard":
                    fields["flag"] = "script_guard"  # the text's guard result does not depend on the take
            else:
                fields.update(checked=0, flag=None)
            if reset_text:
                fields["text_final"] = clip.get("text_auto") or clip["text_src"]
            self.store.update_clip(ds, clip_id, **fields)
            out.update(self.store.get_clip(ds, clip_id))

        with self._regen_lock(ds, vid):
            self._guarded(ds, vid, "regenerate", run)
        return out
