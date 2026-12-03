"""Gradio UI: speak Bangla text with IndicF5 / CosyVoice3 / Chatterbox (base models and every TTS run) and time it.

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

from registry import UPLOAD, Entry, Ref, ref_warning, refs_for, registry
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


VIEW_SLOTS = ("A", "A", "B")  # slot of each status line / ref dropdown: Speak tab's A, A/B tab's A and B


def _entry(label: str | None) -> Entry | None:
    return next((e for e in _entries if e.label == label), None)


def _refs(entry: Entry | None) -> list[Ref]:
    return refs_for(entry, _entries) if entry else []


def _ref(name, choice, upload, upload_text) -> Ref | None:
    """The reference for speaking, resolved against the model loaded in the slot (not a tab's dropdown)."""
    return resolve_ref(choice, _refs(SLOTS[name].entry), upload, upload_text or "")


def _is_f5(*names: str) -> bool:
    return any(SLOTS[n].entry is not None and SLOTS[n].entry.family == "f5" for n in names)


def _view(busy: dict | None = None) -> tuple:
    """Every slot status line (both tabs show slot A) and both F5 sliders, from the slots' state."""
    busy = busy or {}
    return (*(busy.get(n, SLOTS[n].status) for n in VIEW_SLOTS),
            gr.update(visible=_is_f5("A")), gr.update(visible=_is_f5("A", "B")))


def rescan():
    global _entries
    _entries = registry()
    return gr.update(choices=[e.label for e in _entries])


def _ref_choices(entry: Entry | None) -> list[str]:
    return [r.label for r in _refs(entry)] + [UPLOAD]


def pick_model(label):
    choices = _ref_choices(_entry(label))
    return gr.update(choices=choices, value=choices[0])


def pick_ref(choice):
    up = choice == UPLOAD
    return gr.update(visible=up), gr.update(visible=up)


def ref_note(label, choice, upload) -> str:
    """The F5 long-reference warning for the model and reference picked in a slot's dropdowns ("" when fine)."""
    entry = _entry(label)
    if entry is None:
        return ""
    if choice == UPLOAD:
        ref = Ref("upload", Path(upload), "") if upload else None
    else:
        ref = next((r for r in _refs(entry) if r.label == choice), None)
    return ref_warning(entry.family, ref) or ""


def load(name, label, choice, upload, upload_text, *ref_values):
    """Outputs: the three ref dropdowns, then _view(). The slot's ref dropdowns get the loaded model's clips."""
    skip = (gr.skip(),) * len(VIEW_SLOTS)
    entry = _entry(label)
    if entry is None:
        yield *skip, *_view({name: "Pick a model."})
        return
    yield *skip, *_view({name: f"loading {entry.label} …"})
    warm = resolve_ref(choice, _refs(entry), upload, upload_text or "") or next(iter(_refs(entry)), None)
    SLOTS[name].load(entry, warm)
    loaded = SLOTS[name].entry
    choices = _ref_choices(loaded)
    refs = [gr.update(choices=choices, value=v if v in choices else choices[0]) if n == name and loaded else gr.skip()
            for n, v in zip(VIEW_SLOTS, ref_values)]
    yield *refs, *_view()


def _run(name, ctl, text, seed, steps, ab_id=None):
    """Yield ("chunk", (sr, int16)) while speaking, then ("done", result, ref, label) or ("refused", message)."""
    slot = SLOTS[name]
    ref = _ref(name, *ctl)
    label = slot.entry.label if slot.entry else "?"
    try:
        for item in slot.speak(text, ref, seed, steps, ab_id):
            if isinstance(item, SpeakResult):
                yield "done", item, ref, label
            else:
                yield "chunk", (slot.sample_rate, item)
    except NotReady as exc:
        yield "refused", f"**{exc}**"


def _finish(name, res, ref, label, history):
    history = history + [history_row(name, label, ref, res)]
    entry = SLOTS[name].entry
    warn = ref_warning(entry.family if entry else None, ref)
    md = f"**{warn}**\n\n{metrics_md(res)}" if warn else metrics_md(res)
    return md, str(res.wav_path) if res.wav_path else None, sentence_rows(res), history


def speak_one(choice, upload, upload_text, text, seed, steps, history):
    """Outputs: audio, metrics, wav, sentences, history table, history state, then _view()."""
    skip = gr.skip()
    yield skip, "speaking …", None, None, skip, skip, *_view()
    for kind, *rest in _run("A", (choice, upload, upload_text), text, seed, steps):
        if kind == "chunk":
            yield rest[0], skip, skip, skip, skip, skip, *(skip,) * 5
        elif kind == "refused":
            yield skip, rest[0], None, None, skip, skip, *_view()
        else:
            md, wav, rows, history = _finish("A", *rest, history)
            yield skip, md, wav, rows, history, history, *_view()
    # a worker death mid-Speak unloads the slot; show it in the Speak tab
    yield *(skip,) * 6, *_view()


def _summary(results: dict) -> str:
    def cell(res, attr, fmt):
        v = getattr(res, attr) if res else None
        return "-" if v is None else format(v, fmt)
    rows = ["| | first audio ms | total ms | RTF |", "|---|---|---|---|"]
    for name, (label, res) in results.items():
        rows.append(f"| {name}: {label} | {cell(res, 'first_audio_ms', '.0f')} | {cell(res, 'total_ms', '.0f')} "
                    f"| {cell(res, 'rtf', '.3f')} |")
    return "\n".join(rows)


def speak_ab(choice_a, up_a, text_a, choice_b, up_b, text_b, text, seed, steps, history):
    """A to completion, then B; never both at once.
    Outputs: audio, metrics, wav per slot, summary, history table, history state, then _view()."""
    ab_id = uuid.uuid4().hex[:12]
    ctls = {"A": (choice_a, up_a, text_a), "B": (choice_b, up_b, text_b)}
    results = {n: (SLOTS[n].entry.label if SLOTS[n].entry else "-", None) for n in ("A", "B")}
    skip = gr.skip()
    out = {"A": [skip, "waiting …", None], "B": [skip, "waiting …", None]}

    def frame(summary=skip, hist=skip, view=True):
        return (*out["A"], *out["B"], summary, hist, hist, *(_view() if view else (skip,) * 5))

    yield frame()
    for name in ("A", "B"):
        out[name][1:] = ["speaking …", None]
        yield frame()
        for kind, *rest in _run(name, ctls[name], text, seed, steps, ab_id):
            if kind == "chunk":
                out[name][0] = rest[0]
                yield frame(view=False)
                out[name][0] = skip
            elif kind == "refused":
                out[name][1] = rest[0]
            else:
                res, label = rest[0], rest[2]
                results[name] = (label, res)
                md, wav, _, history = _finish(name, *rest, history)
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
        status = gr.Markdown(SLOTS[name].status)
        ref = gr.Dropdown([UPLOAD], value=UPLOAD, label="Reference voice")
        upload = gr.Audio(sources=["upload"], type="filepath", label="Reference clip", visible=False)
        upload_text = gr.Textbox(label="Its transcript", visible=False)
        note = gr.Markdown("")
    rescan_btn.click(rescan, None, model)
    model.change(pick_model, model, ref)
    ref.change(pick_ref, ref, [upload, upload_text])
    for comp in (model, ref, upload):
        comp.change(ref_note, [model, ref, upload], note)
    return model, ref, upload, upload_text, load_btn, status


def stop_all() -> None:
    for slot in SLOTS.values():
        slot.stop()


def build() -> gr.Blocks:
    with gr.Blocks(title="Bangla TTS playground") as demo:
        gr.Markdown("## Bangla TTS playground: IndicF5 / CosyVoice3 / Chatterbox latency\nSpeaks through RealtimeTTS "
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
        hist = gr.Dataframe(headers=HISTORY_HEADERS, label="History", interactive=False)

        ctls = (ctl, ctl_a, ctl_b)  # in VIEW_SLOTS order
        view = [*(c[5] for c in ctls), steps, ab_steps]
        for name, c in zip(VIEW_SLOTS, ctls):
            c[4].click(partial(load, name), [*c[:4], *(x[1] for x in ctls)], [*(x[1] for x in ctls), *view],
                       **WORKER)
        speak_ev = speak_btn.click(speak_one, [*ctl[1:4], text, seed, steps, history],
                                   [audio, metrics, wav, sents, hist, history, *view], **WORKER)
        stop_btn.click(SLOTS["A"].stop, None, None, cancels=[speak_ev], concurrency_limit=None)
        ab_ev = ab_btn.click(speak_ab, [*ctl_a[1:4], *ctl_b[1:4], ab_text, ab_seed, ab_steps, history],
                             [audio_a, metrics_a, wav_a, audio_b, metrics_b, wav_b, summary, hist, history, *view],
                             **WORKER)
        ab_stop.click(stop_all, None, None, cancels=[ab_ev], concurrency_limit=None)
    return demo


demo = build()

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7862)))
