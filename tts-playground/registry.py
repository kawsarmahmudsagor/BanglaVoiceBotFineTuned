"""Model registry for the TTS playground: base models plus every TTS checkpoint the training platform wrote.

Runs are discovered from TTS_RUNS_ROOT (default /srv/mlops/runs) on each call. Per run one entry: its export
(f5-ckpt / cosyvoice-dir), else the `final` checkpoint once it holds `.complete`. Run reference clips are the *.wav
files of the entry's refs dir that have a matching *.txt transcript.

Every model also gets the reference voices of the model docs (DOC_REFS): the Bangla voice from the chatterbox-bangla
card first, then the clip its own family's docs use. They are downloaded at a pinned revision when first used
(fetch_ref). Chatterbox models also offer their built-in voice (conds.pt): an empty ref_wav for the worker.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.parse
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path

RUNS_ROOT = Path(os.environ.get("TTS_RUNS_ROOT", "/srv/mlops/runs"))
UPLOAD = "Upload…"
_BACKENDS = ("f5", "cosyvoice", "chatterbox")
REF_CACHE = Path(os.environ.get("TTS_REF_CACHE", Path.home() / ".cache" / "tts-playground" / "refs"))
# F5's preprocess_ref_audio_text cuts a longer reference to 12 s but keeps the whole transcript: garbled speech.
F5_REF_MAX_S = 12.0


@dataclass(frozen=True)
class Entry:
    label: str
    family: str
    ckpt: str
    refs_dir: Path | None
    run: str | None
    dataset: str | None = None  # a run's train dataset name
    run_name: str | None = None  # the run's readable name from name.json (platform), if any


@dataclass(frozen=True)
class Remote:
    """A docs clip: `path` in the Hugging Face repo `repo` at `revision`, or (repo "") `path` is a URL."""
    repo: str
    path: str
    revision: str = "main"


@dataclass(frozen=True)
class Ref:
    label: str
    wav: Path | None  # None until fetch_ref() downloads a remote clip; unused for the built-in voice
    text: str
    remote: Remote | None = None
    builtin: bool = False
    model_voice: bool = False  # a voice shipped with the run (Chatterbox voices/<speaker>.pt); wav is the .pt


class RefUnavailable(Exception):
    """A docs clip could not be downloaded; the message is meant for the user."""


BUILTIN_REF = Ref("Model voice · Chatterbox Bangla built-in (conds.pt)", None, "", builtin=True)
# Bangla voice from the BosonLab/chatterbox-bangla model card (audios/refs/005.wav, 4.4 s, 16 kHz). The card gives no
# transcript; this one is Whisper large-v3-turbo-bn's (Chatterbox ignores it, F5 and CosyVoice need it).
BANGLA_DOC_REFS = [
    Ref("Docs voice · Bangla news reader (Chatterbox Bangla card)", None,
        "প্রধানমন্ত্রী নরেন্দ্র মোদী আজ পুনেই সাতারা ও পার্লিতে জনসভায় যোগ দিচ্ছেন",
        Remote("BosonLab/chatterbox-bangla", "audios/refs/005.wav", "025a56f71bef7fddc9ee878c9e9557d2ca559499")),
]
FAMILY_DOC_REFS = {
    # the IndicF5 card's example prompt (gated repo: needs the accepted terms and an HF login)
    "f5": [Ref("Docs voice · Punjabi speaker (IndicF5 card)", None,
               "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।",
               Remote("ai4bharat/IndicF5", "prompts/PAN_F_HAPPY_00001.wav",
                      "fb652a96e508091045890dae5bb99fe511facbcf"))],
    # upstream CosyVoice example.py's zero-shot prompt
    "cosyvoice": [Ref("Docs voice · Mandarin speaker (CosyVoice examples)", None, "希望你以后能够做的比我还好呦。",
                      Remote("", "https://raw.githubusercontent.com/FunAudioLLM/CosyVoice/"
                                 "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc/asset/zero_shot_prompt.wav"))],
    "chatterbox": [],
}


BASE_MODELS = [
    Entry("Base · IndicF5 (ai4bharat)", "f5", "ai4bharat/IndicF5", None, None),
    Entry("Base · Bengali CosyVoice3 (kawshikbuet17)", "cosyvoice", "kawshikbuet17/bengali-cosyvoice3-tts", None, None),
    Entry("Base · Fun-CosyVoice3 0.5B (FunAudioLLM)", "cosyvoice", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", None, None),
    Entry("Base · Chatterbox Bangla (BosonLab)", "chatterbox", "BosonLab/chatterbox-bangla", None, None),
]


def model_name(base_model: str | None, backend: str) -> str:
    """Readable name of a base model: its BASE_MODELS label without "Base · ", else the repo id (else the backend)."""
    for e in BASE_MODELS:
        if e.ckpt == base_model:
            return e.label.removeprefix("Base · ")
    return base_model or backend


def _load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _json(path: Path) -> dict:
    data = _load(path)
    return data if isinstance(data, dict) else {}


def run_name(run: Path) -> str | None:
    """The run's readable name from <run>/name.json (written by the platform), or None if missing or unreadable."""
    name = _json(Path(run) / "name.json").get("name")
    return name.strip() or None if isinstance(name, str) else None


def _prepared_refs(run: Path) -> Path | None:
    data = _load(run / "prepared_refs.json")
    for item in data if isinstance(data, list) else []:
        if isinstance(item, dict) and item.get("role") == "train" and item.get("path"):
            refs = Path(item["path"]) / "refs"
            if refs.is_dir():
                return refs
    return None


def _run_entry(run: Path) -> Entry | None:
    cfg = _json(run / "config.json")
    backend = cfg.get("backend")
    if cfg.get("task") != "tts" or backend not in _BACKENDS:
        return None
    train = ((cfg.get("datasets") or {}).get("train") or {}).get("name", "?")
    desc = f"FT · {model_name(cfg.get('base_model'), backend)}"
    if cfg.get("name"):
        desc += f" · recipe {cfg['name']}"
    desc += f" · data {train} · {run.name}"
    status = _json(run / "status.json")
    msg = str(status.get("message", "")).lower()
    failed = status.get("phase") != "export" and any(w in msg for w in ("error", "killed", "failed"))
    ckpt, kind, export_dir = None, None, None
    arts = _json(run / "export" / "manifest.json").get("artifacts")
    for art in arts if isinstance(arts, list) else []:
        if not isinstance(art, dict):
            continue
        p = run / "export" / art.get("path", "")
        if p.is_dir():
            ckpt, kind, export_dir = p, f"{art.get('format')} export", p
            cer = (_json(run / "eval" / "results.json").get("metrics") or {}).get("cer")
            if isinstance(cer, (int, float)):
                kind += f", eval CER {cer:.1%}"
            break
    final = run / "checkpoints" / "final"
    if ckpt is None and (final / ".complete").exists():
        ckpt, kind = final, "final"
    if ckpt is None:
        return None
    refs = export_dir / "refs" if export_dir and (export_dir / "refs").is_dir() else _prepared_refs(run)
    tail = f"{kind}" + (" · run failed" if failed else "")
    name = run_name(run)
    label = f"{name} · {tail} ({run.name})" if name else f"{desc} · {tail}"
    return Entry(label, backend, str(ckpt), refs, run.name, train, name)


def registry(root: Path | None = None) -> list[Entry]:
    """Base models, then the TTS runs newest first (by run dir mtime)."""
    root = Path(root) if root is not None else RUNS_ROOT
    runs = sorted((r for r in root.glob("r-*") if r.is_dir()), key=lambda r: r.stat().st_mtime, reverse=True)
    return list(BASE_MODELS) + [e for e in map(_run_entry, runs) if e]


def _model_voices(entry: Entry) -> list[Ref]:
    """The run's built-in voices: Chatterbox exports ship voices/<speaker>.pt (saved Conditionals) next to the weights.
    Offered only for the run itself: they are this model's voices."""
    if entry.family != "chatterbox" or entry.run is None:
        return []
    d = Path(entry.ckpt) / "voices"
    return [Ref(f"Model voice · {p.stem}", p, "", model_voice=True) for p in sorted(d.glob("*.pt"))] if d.is_dir() else []


def _clips(entry: Entry, own: bool) -> list[Ref]:
    """A run's reference clips, labelled by speaker and the dataset they come from (and, listed for another model,
    the run)."""
    refs_dir = entry.refs_dir
    voices = _model_voices(entry) if own else []
    if refs_dir is None or not refs_dir.is_dir():
        return voices
    if own:
        where = f"{entry.dataset or '?'}"
    elif entry.run_name:
        where = f"{entry.run_name}, {entry.run}"
    else:
        where = f"{entry.dataset or '?'}, run {entry.run}"
    out = []
    for wav in sorted(refs_dir.glob("*.wav")):
        txt = wav.with_suffix(".txt")
        if txt.is_file():
            text = txt.read_text(encoding="utf-8").strip()
            if text:
                secs = clip_seconds(wav)
                length = f", {secs:.1f} s" if secs else ""
                out.append(Ref(f"Dataset voice · {wav.stem} ({where}{length})", wav, text))
    return voices + out


def clip_seconds(path: Path | str | None) -> float | None:
    """Length of an audio file from its header; None when it cannot be read."""
    if not path:
        return None
    try:
        import soundfile as sf

        return float(sf.info(str(path)).duration)
    except Exception:  # noqa: BLE001 - missing or unreadable: no length to show
        return None


def ref_warning(family: str | None, ref: Ref | None) -> str | None:
    """A warning for an F5 reference longer than F5_REF_MAX_S, else None."""
    if family != "f5" or ref is None or ref.builtin:
        return None
    secs = clip_seconds(ref.wav)
    if secs is None or secs <= F5_REF_MAX_S:
        return None
    return (f"⚠ The reference is {secs:.1f} s. F5 cuts references to {F5_REF_MAX_S:g} s but keeps the whole "
            f"transcript, so the speech comes out garbled. Use a 6-12 s clip.")


def doc_refs(family: str) -> list[Ref]:
    """The built-in voice (Chatterbox), the Bangla docs voice, then the family's own docs clip."""
    return ([BUILTIN_REF] if family == "chatterbox" else []) + BANGLA_DOC_REFS + FAMILY_DOC_REFS.get(family, [])


def refs_for(entry: Entry, entries: list[Entry]) -> list[Ref]:
    """Usable reference clips. A run: its own clips first (its speaker), then the docs voices. A base model: the docs
    voices, then every run's clips."""
    if entry.run is not None:
        return _clips(entry, own=True) + doc_refs(entry.family)
    return doc_refs(entry.family) + [r for e in entries if e.run for r in _clips(e, own=False)]


def _download(remote: Remote) -> Path:
    if remote.repo:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(remote.repo, remote.path, revision=remote.revision))
    name = Path(urllib.parse.urlparse(remote.path).path).name
    dest = REF_CACHE / hashlib.sha1(remote.path.encode()).hexdigest()[:16] / name
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(name + ".part")
        with urllib.request.urlopen(remote.path, timeout=60) as resp, open(part, "wb") as f:
            shutil.copyfileobj(resp, f)
        part.replace(dest)
    return dest


def fetch_ref(ref: Ref) -> Ref:
    """The ref with a local wav: a docs clip is downloaded (once, cached); any other ref is returned unchanged."""
    if ref.remote is None:
        return ref
    try:
        return replace(ref, wav=_download(ref.remote), remote=None)
    except Exception as exc:  # network, gated repo without access, ...
        raise RefUnavailable(f"could not download the reference clip '{ref.label}': {exc}") from exc


def ref_wav(ref: Ref) -> str:
    """What the worker gets as ref_wav: "" for the built-in voice."""
    return "" if ref.builtin else str(ref.wav)
