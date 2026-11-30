"""Gradio UI: speak Bangla text with IndicF5 / CosyVoice3 (base models and every TTS run) and time it.

Speaks through RealtimeTTS's TextToAudioStream, like LocalVoiceAgent; each model runs in a worker process inside
its backend venv (slots.py). This file is only the page: building it starts no worker, launching needs __main__.

Run: ./run.sh
"""
from __future__ import annotations

import atexit
import os
import uuid
from functools import partial
from pathlib import Path

import gradio as gr

from registry import UPLOAD, Entry, Ref, refs_for, registry
from runlog import LOG_PATH
from slots import (HISTORY_HEADERS, SENTENCE_HEADERS, NotReady, Slot, history_row, metrics_md, resolve_ref,
                   sentence_rows)
from speak import SpeakResult

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
LOGS = HERE / "logs"
DEFAULT_TEXT = "আমি বাংলায় কথা বলতে পারি। আজ আবহাওয়া খুব সুন্দর, চলো বাইরে একটু হাঁটতে যাই।"
WORKER = dict(concurrency_id="worker", concurrency_limit=1)  # one load or speak at a time: slots share the GPU

SLOTS = {"A": Slot("A", REPO, LOGS), "B": Slot("B", REPO, LOGS)}
_entries: list[Entry] = registry()


@atexit.register
def _close_slots() -> None:
    for slot in SLOTS.values():
        slot.close()


def _entry(label: str | None) -> Entry | None:
    return next((e for e in _entries if e.label == label), None)


def _refs(label: str | None) -> list[Ref]:
    entry = _entry(label)
    return refs_for(entry, _entries) if entry else []


def _ref(label, choice, upload, upload_text) -> Ref | None:
    return resolve_ref(choice, _refs(label), upload, upload_text or "")


def _is_f5(*names: str) -> bool:
    return any(SLOTS[n].entry is not None and SLOTS[n].entry.family == "f5" for n in names)


def rescan():
    global _entries
    _entries = registry()
    return gr.update(choices=[e.label for e in _entries])


def pick_model(label):
    choices = [r.label for r in _refs(label)] + [UPLOAD]
    return gr.update(choices=choices, value=choices[0])


def pick_ref(choice):
    up = choice == UPLOAD
    return gr.update(visible=up), gr.update(visible=up)


def load(name, steps_for, label, choice, upload, upload_text):
    entry = _entry(label)
    if entry is None:
        yield "Pick a model.", gr.skip()
        return
    yield f"loading {entry.label} …", gr.skip()
    warm = _ref(label, choice, upload, upload_text) or next(iter(_refs(label)), None)
    status = SLOTS[name].load(entry, warm)
    yield status, gr.update(visible=_is_f5(*steps_for))


def _run(name, ctl, text, seed, steps, ab_id=None):
    """Yield ("chunk", (sr, int16)) while speaking, then ("done", result, ref) or ("refused", message)."""
    slot = SLOTS[name]
    ref = _ref(*ctl)
    try:
        for item in slot.speak(text, ref, seed, steps, ab_id):
            if isinstance(item, SpeakResult):
                yield "done", item, ref
            else:
                yield "chunk", (slot.sample_rate, item)
    except NotReady as exc:
        yield "refused", f"**{exc}**"


def _finish(name, res, ref, history):
    history = history + [history_row(name, SLOTS[name].entry.label if SLOTS[name].entry else "?", ref, res)]
    return metrics_md(res), str(res.wav_path) if res.wav_path else None, sentence_rows(res), history


def speak_one(model, choice, upload, upload_text, text, seed, steps, history):
    yield gr.skip(), "speaking …", None, None, gr.skip(), gr.skip()
    for kind, *rest in _run("A", (model, choice, upload, upload_text), text, seed, steps):
        if kind == "chunk":
            yield rest[0], gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        elif kind == "refused":
            yield gr.skip(), rest[0], None, None, gr.skip(), gr.skip()
        else:
            md, wav, rows, history = _finish("A", rest[0], rest[1], history)
            yield gr.skip(), md, wav, rows, history, history


def _summary(results: dict) -> str:
    def cell(res, attr, fmt):
        v = getattr(res, attr) if res else None
        return "-" if v is None else format(v, fmt)
    rows = ["| | first audio ms | total ms | RTF |", "|---|---|---|---|"]
    for name, res in results.items():
        label = SLOTS[name].entry.label if SLOTS[name].entry else "-"
        rows.append(f"| {name}: {label} | {cell(res, 'first_audio_ms', '.0f')} | {cell(res, 'total_ms', '.0f')} "
                    f"| {cell(res, 'rtf', '.3f')} |")
    return "\n".join(rows)


def speak_ab(model_a, choice_a, up_a, text_a, model_b, choice_b, up_b, text_b, text, seed, steps, history):
    """A to completion, then B; never both at once. Outputs: audio, metrics, wav per slot, summary, history."""
    ab_id = uuid.uuid4().hex[:12]
    ctls = {"A": (model_a, choice_a, up_a, text_a), "B": (model_b, choice_b, up_b, text_b)}
    results: dict[str, SpeakResult | None] = {"A": None, "B": None}
    out = {"A": [gr.skip(), "waiting …", None], "B": [gr.skip(), "waiting …", None]}
    skip = gr.skip()

    def frame(summary=skip, hist=skip):
        return (*out["A"], *out["B"], summary, hist, hist)

    yield frame()
    for name in ("A", "B"):
        out[name][1:] = ["speaking …", None]
        yield frame()
        for kind, *rest in _run(name, ctls[name], text, seed, steps, ab_id):
            if kind == "chunk":
                out[name][0] = rest[0]
                yield frame()
                out[name][0] = skip
            elif kind == "refused":
                out[name][1] = rest[0]
            else:
                results[name] = rest[0]
                md, wav, _, history = _finish(name, rest[0], rest[1], history)
                out[name][1:] = [md, wav]
        yield frame()
    yield frame(_summary(results), history)


def _slot_controls(name: str):
    with gr.Column():
        gr.Markdown(f"**Slot {name}**")
        with gr.Row():
            model = gr.Dropdown([e.label for e in _entries], label="Model", scale=4)
            rescan_btn = gr.Button("Rescan runs", scale=1)
            load_btn = gr.Button("Load", variant="primary", scale=1)
        status = gr.Markdown("Not loaded.")
        ref = gr.Dropdown([UPLOAD], value=UPLOAD, label="Reference voice")
        upload = gr.Audio(sources=["upload"], type="filepath", label="Reference clip", visible=False)
        upload_text = gr.Textbox(label="Its transcript", visible=False)
    rescan_btn.click(rescan, None, model)
    model.change(pick_model, model, ref)
    ref.change(pick_ref, ref, [upload, upload_text])
    return model, ref, upload, upload_text, load_btn, status


def _wire_load(name, steps_for, ctl, steps):
    model, ref, upload, upload_text, load_btn, status = ctl
    load_btn.click(partial(load, name, steps_for), [model, ref, upload, upload_text], [status, steps], **WORKER)


def stop_all() -> None:
    for slot in SLOTS.values():
        slot.stop()


def build() -> gr.Blocks:
    with gr.Blocks(title="Bangla TTS playground") as demo:
        gr.Markdown("## Bangla TTS playground: IndicF5 / CosyVoice3 latency\nSpeaks through RealtimeTTS "
                    "(TextToAudioStream), like LocalVoiceAgent; each model runs in a worker in its backend venv.")
        gr.Markdown(f"Every load and Speak is appended to `{LOG_PATH}` (JSONL, seconds).")
        history = gr.State([])
        with gr.Tab("Speak"):
            ctl = _slot_controls("A")
            text = gr.Textbox(DEFAULT_TEXT, lines=4, label="Text")
            with gr.Row():
                seed = gr.Number(0, precision=0, label="Seed")
                steps = gr.Slider(8, 64, value=32, step=1, label="F5 steps (nfe_step)", visible=False)
            with gr.Row():
                speak_btn = gr.Button("Speak", variant="primary")
                stop_btn = gr.Button("Stop")
            audio = gr.Audio(streaming=True, autoplay=True, label="Output (streamed)")
            metrics = gr.Markdown()
            wav = gr.File(label="Full WAV")
            sents = gr.Dataframe(headers=SENTENCE_HEADERS, label="Per sentence", interactive=False)
            _wire_load("A", ("A",), ctl, steps)
        with gr.Tab("A/B"):
            with gr.Row():
                ctl_a = _slot_controls("A")
                ctl_b = _slot_controls("B")
            ab_text = gr.Textbox(DEFAULT_TEXT, lines=4, label="Text")
            with gr.Row():
                ab_seed = gr.Number(0, precision=0, label="Seed")
                ab_steps = gr.Slider(8, 64, value=32, step=1, label="F5 steps (nfe_step)", visible=False)
            with gr.Row():
                ab_btn = gr.Button("Speak A then B", variant="primary")
                ab_stop = gr.Button("Stop")
            with gr.Row():
                with gr.Column():
                    audio_a = gr.Audio(streaming=True, autoplay=True, label="A (streamed)")
                    metrics_a = gr.Markdown()
                    wav_a = gr.File(label="A: full WAV")
                with gr.Column():
                    audio_b = gr.Audio(streaming=True, autoplay=True, label="B (streamed)")
                    metrics_b = gr.Markdown()
                    wav_b = gr.File(label="B: full WAV")
            summary = gr.Markdown()
            _wire_load("A", ("A", "B"), ctl_a, ab_steps)
            _wire_load("B", ("A", "B"), ctl_b, ab_steps)
        hist = gr.Dataframe(headers=HISTORY_HEADERS, label="History", interactive=False)

        speak_ev = speak_btn.click(speak_one, [*ctl[:4], text, seed, steps, history],
                                   [audio, metrics, wav, sents, hist, history], **WORKER)
        stop_btn.click(SLOTS["A"].stop, None, None, cancels=[speak_ev], concurrency_limit=None)
        ab_ev = ab_btn.click(speak_ab, [*ctl_a[:4], *ctl_b[:4], ab_text, ab_seed, ab_steps, history],
                             [audio_a, metrics_a, wav_a, audio_b, metrics_b, wav_b, summary, hist, history],
                             **WORKER)
        ab_stop.click(stop_all, None, None, cancels=[ab_ev], concurrency_limit=None)
    return demo


demo = build()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7862)))
