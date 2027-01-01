"""Runs the trainer that ships with the model (train/ of the Hugging Face repo) as a child process.

The repo describes one way to fine-tune: all float32 weights with a fresh optimizer, then the average of the last
checkpoints, then a short int4 quantization-aware phase, then the .tzf.gz export. This module calls its scripts
(run.py, checkpoint.py, export_tzf_zapformer.py) in that order from a private copy, with three repairs:
- export_tzf_zapformer.py imports load_model_state, which its model_io.py lacks at the pinned revision;
- the validation interval is a constant in train.py;
- checkpoint.py refuses the trainer's own files (they hold a Path), so those are slimmed to plain weights first.
"""
from __future__ import annotations

import gzip
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

START_STEP = 1000   # the trainer starts a fine-tune at a positive step; the repo uses 1000
TOKENIZER_SIZE = 1024
ICEFALL = Path(__file__).resolve().parents[1] / ".upstream" / "icefall"

LOAD_MODEL_STATE = '''

def load_model_state(path):
    """Added by the tinyasr backend: float weights of a .pt or .safetensors file, quantization wrappers removed."""
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(str(path))
    import torch
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    return {k.replace(".parametrizations.weight.original", ".weight"): v for k, v in state.items()}
'''
_TRAIN = re.compile(r"batch (\d+), loss\[loss=([^,]+),.*?tot_loss\[loss=([^,]+),.*?lr: ([\d.e+-]+)")
_VALID = re.compile(r"validation: loss=([^,]+),")


def copy_trainer(snap: Path, dst: Path, *, valid_steps: int, overrides: dict) -> Path:
    """A private copy of train/ with the repairs; `overrides` go into the recipe's trainer arguments."""
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(snap / "train", dst)   # follows the hub cache's links: run.py resolves its own path
    io = dst / "model_io.py"
    if "def load_model_state" not in io.read_text(encoding="utf-8"):
        with io.open("a", encoding="utf-8") as f:
            f.write(LOAD_MODEL_STATE)
    train = dst / "zapformer_v10" / "train.py"
    src = train.read_text(encoding="utf-8")
    new, n = re.subn(r'"valid_interval": \d+', f'"valid_interval": {valid_steps}', src)
    if n != 1:
        raise RuntimeError("train.py has no single valid_interval constant; the trainer changed, check the revision")
    train.write_text(new, encoding="utf-8")
    recipe = json.loads((dst / "recipes" / "zapformer_c6.json").read_text(encoding="utf-8"))
    recipe["args"].update(overrides)
    (dst / "config.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return dst


def copy_tokenizer(snap: Path, folder: str, tokenizer: str, lang: str, dst: Path) -> Path:
    """The trainer reads <dir>/<lang>/tokenizer.model; the repo names the folder tok_<lang>."""
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(snap / folder / tokenizer, dst / lang)
    return dst


def stage_command(trainer: Path, *, exp: Path, init: Path, tok: Path, mix: Path, dev: Path, lang: str, start: int,
                  end: int, cooldown: int, lr_scale: float, max_duration: int, save_every: int, qat: bool) -> list[str]:
    cmd = [sys.executable, str(trainer / "run.py"), "--icefall-root", str(ICEFALL), "--config",
           str(trainer / "config.json"), "--exp-dir", str(exp), "--init", str(init), "--tok-dir", str(tok),
           "--mix", str(mix), "--dev", str(dev), "--langs", lang, "--gpus", "0", "--start-step", str(start),
           "--end-step", str(end), "--cooldown", str(cooldown), "--lr-scale", str(lr_scale),
           "--max-duration", str(max_duration), "--save-every", str(save_every)]
    return cmd + (["--qat"] if qat else [])


def resume_command(exp: Path, step: int) -> tuple[list[str], dict[str, str], Path]:
    """The trainer's own command (run.py saved it in launch.json), started from checkpoint-<step>.pt with its
    optimizer. run.py itself only starts new experiments."""
    saved = json.loads((exp / "launch.json").read_text(encoding="utf-8"))
    cmd, env = list(saved["command"]), dict(saved["environment"])
    cmd[cmd.index("--start-batch") + 1] = str(step)
    support = Path(cmd[1]).parents[1] / "support"
    env.update(TRAINING_ROOT=str(support), LHOTSE_DUR_TOL="30.0", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="0",
               PYTHONPATH=os.pathsep.join(map(str, (ICEFALL, support, support / "tdt"))))
    return cmd, env, support.parent


def float_checkpoints(exp: Path) -> dict[int, Path]:
    """Finished trainer checkpoints by step (the start checkpoint is not one: it has no optimizer)."""
    found = {int(m.group(1)): p for p in exp.glob("checkpoint-*.pt")
             if (m := re.fullmatch(r"checkpoint-(\d+)\.pt", p.name))}
    return {s: p for s, p in sorted(found.items()) if s > START_STEP}


def parse_line(line: str) -> dict | None:
    """Trainer log line -> {"batch", "loss", "avg_loss", "lr"} or {"val_loss"}; None for anything else."""
    if m := _TRAIN.search(line):
        return {"batch": int(m[1]), "loss": float(m[2]), "avg_loss": float(m[3]), "lr": float(m[4])}
    if m := _VALID.search(line):
        return {"val_loss": float(m[1])}
    return None


def run(cmd: list[str], *, on_line: Callable[[str], None] = lambda s: None, stop=None, env: dict | None = None,
        cwd: Path | None = None) -> bool:
    """Run a command, passing its output through. True when it finished, False when a stop was asked for (the child
    is ended; its last saved checkpoint stays). Raises when it fails."""
    proc = subprocess.Popen(cmd, cwd=cwd, env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace")
    lines: queue.Queue = queue.Queue()

    def pump():
        for s in proc.stdout:
            lines.put(s)
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    tail: list[str] = []
    try:
        while True:
            if stop is not None and stop.requested:
                return False
            try:
                s = lines.get(timeout=1)
            except queue.Empty:
                continue
            if s is None:
                break
            print(s, end="", flush=True)
            tail = [*tail[-30:], s]
            on_line(s)
        if proc.wait() != 0:
            if stop is not None and stop.requested:   # the signal reached the child before us
                return False
            oom = next((s for s in tail if "out of memory" in s), None)
            if oom:
                raise RuntimeError("CUDA out of memory: lower hparams.max_duration or free the GPU")
            raise RuntimeError(f"{Path(cmd[1]).name} failed (exit {proc.returncode}): {(tail or [''])[-1].strip()[:300]}")
        return True
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def slim(src: Path, dst: Path) -> Path:
    """Only the weights (of our own trainer's file), with quantization wrappers removed."""
    import torch

    c = torch.load(src, map_location="cpu", weights_only=False)
    state = {k.replace(".parametrizations.weight.original", ".weight"): v for k, v in c["model"].items()}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save({"model": state, "batch_idx_train": c.get("batch_idx_train")}, tmp)
    os.replace(tmp, dst)
    return dst


def average(trainer: Path, inputs: list[Path], out: Path, step: int) -> Path:
    out.unlink(missing_ok=True)
    run([sys.executable, str(trainer / "checkpoint.py"), *map(str, inputs), "--output", str(out), "--step", str(step)])
    return out


def export_tzf(trainer: Path, weights: Path, tok: Path, lang: str, out_gz: Path) -> Path:
    """int4 .tzf.gz, the format the library loads."""
    raw = out_gz.with_suffix("")
    run([sys.executable, str(trainer / "export_tzf_zapformer.py"), str(weights), str(tok), str(raw), "--langs", lang,
         "--tok-size", str(TOKENIZER_SIZE), "--int4", "1", "--int8", "0"])
    out_gz.write_bytes(gzip.compress(raw.read_bytes(), 9, mtime=0))
    raw.unlink()
    return out_gz
