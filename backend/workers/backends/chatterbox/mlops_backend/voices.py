"""Built-in voices for a Chatterbox export: `voices/<speaker>.pt`, one Conditionals per reference clip in `refs/`.

Chatterbox picks a voice from Conditionals (voice-encoder embedding, prompt speech tokens, S3Gen reference). Computing
them once per speaker and shipping them with the weights lets a client speak in that voice without a reference clip
(the playground worker loads a `.pt` voice with Conditionals.load). Also runnable on an existing export:

    python -m mlops_backend.voices <export_dir> [--device cpu]
"""
from __future__ import annotations

import argparse
from pathlib import Path

EXAGGERATION = 0.5  # the playground worker's generate() default (tts-playground/worker_chatterbox.py)


def write_voices(model, out: Path, exaggeration: float = EXAGGERATION) -> list[str]:
    """Write out/voices/<stem>.pt for every out/refs/<stem>.wav; returns the stems written. A clip the model cannot
    read is skipped with a warning (the export keeps its other voices)."""
    out = Path(out)
    refs = sorted((out / "refs").glob("*.wav")) if (out / "refs").is_dir() else []
    written = []
    for wav in refs:
        try:
            model.prepare_conditionals(str(wav), exaggeration=exaggeration)
            (out / "voices").mkdir(exist_ok=True)
            model.conds.save(out / "voices" / f"{wav.stem}.pt")
        except Exception as e:  # noqa: BLE001 - one bad clip must not fail the export
            print(f"warning: no built-in voice from {wav} ({e})", flush=True)
            continue
        written.append(wav.stem)
    return written


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Add built-in voices (voices/<speaker>.pt) to a Chatterbox export dir")
    p.add_argument("export_dir", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args(argv)
    from .code import import_kit

    model = import_kit().ChatterboxTTS.from_local(a.export_dir, device=a.device)
    names = write_voices(model, a.export_dir)
    print(f"built-in voices: {', '.join(names) or 'none'}")
    return 0 if names else 1


if __name__ == "__main__":
    raise SystemExit(main())
