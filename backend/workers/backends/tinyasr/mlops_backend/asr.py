"""tinyasr family handlers (`tinyasr-cuts`): prepare, train, eval, export.
Full fine-tuning only: it is the one method the model's own guide describes. torch is imported in the child process and
in trainer.slim, never here."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path

from app.core.backend_kit import (
    NanGuard, StopFlag, eval_opts, export_all, init_source, keep_checkpoints, mark_complete, max_skip_share,
    prune_checkpoints, write_init_meta,
)
from app.core.backend_kit.runutil import dir_artifact, eval_ds, eval_rows, max_val_samples, train_ref
from app.core.contract import Phase, RunConfig, RunDir, write_prepared_refs
from app.core.evaluation import ASR_MAX_SAMPLES, baseline_metrics, merge_results, run_asr_eval
from app.core.prepare import PrepareError, ensure_prepared

from . import trainer as tr
from .models import MODELS, VAD_FILE, snapshot
from .prepare.cuts import build_cuts, cuts_spec, head_cuts

BACKEND = "tinyasr"
FORMAT = "tinyasr-float"   # init_meta format: final/model.pt, float32 weights


# ---- prepare -----------------------------------------------------------------------------------------------------

def load_tokenizer(snap: Path, tok_dir: Path, lang: str):
    """The trainer's own tokenizer wrapper, so prepare and training agree on what is unknown."""
    os.environ.update(V5_LANGS=lang, V5_OWN_PIECES=lang, V5_TOK_SIZE=str(tr.TOKENIZER_SIZE), V5_TOK_ALIAS="",
                      V5_BPE_DROPOUT="0.0")
    spec = importlib.util.spec_from_file_location("tinyasr_v5tok", snap / "train" / "support" / "v5tok.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Tokenizer(str(tok_dir))


def unknown_chars(tok, lang: str):
    """text -> its characters that become <unk> (id 2); the trainer silently drops such clips."""
    def unknown(text: str) -> str:
        if 2 not in tok.encode(text, lang):
            return ""
        return "".join(c for c in dict.fromkeys(text) if 2 in tok.encode(c, lang)) or "?"

    return unknown


def prepare(rd: RunDir, cfg: RunConfig, rep) -> int:
    m, snap = MODELS[cfg.base_model], snapshot(cfg.base_model)
    tok_dir = tr.copy_tokenizer(snap, m.folder, m.tokenizer, m.lang, rd.path / "work" / "tokenizer")
    sha = hashlib.sha256((tok_dir / m.lang / "tokenizer.model").read_bytes()).hexdigest()[:16]
    tok = load_tokenizer(snap, tok_dir, m.lang)
    ds = cfg.datasets["train"]   # the eval reads the source clips, so only the train dataset is converted
    info = ensure_prepared(cfg, ds, cuts_spec(cfg, sha), build_cuts(unknown_chars(tok, m.lang), m.lang, cfg.seed, rep),
                           splits=["train", "val"], max_skip_share=max_skip_share(cfg))
    groups = json.loads((Path(info.path) / "groups.json").read_text(encoding="utf-8"))
    mix_weights(groups, cfg.hparams.get("mix_weights") or {})   # a wrong group name fails here, not after the GPU wait
    write_prepared_refs(rd, [{"role": "train", **info.model_dump()}])
    return 0


# ---- train -------------------------------------------------------------------------------------------------------

def mix_weights(groups: dict[str, dict], factors: dict[str, float]) -> dict[str, float]:
    """Share of the batches per group: its clips times the recipe's factor (1 when not named, 0 leaves it out)."""
    if unknown := sorted(set(factors) - set(groups)):
        raise PrepareError(f"hparams.mix_weights names groups the dataset lacks: {', '.join(unknown)} "
                           f"(it has {', '.join(sorted(groups))})")
    w = {g: v["clips"] * float(factors.get(g, 1.0)) for g, v in groups.items()}
    total = sum(w.values())
    if total <= 0:
        raise PrepareError("hparams.mix_weights leaves no training data")
    return {g: x / total for g, x in w.items() if x > 0}


def plan(hp: dict, hours: float) -> dict:
    """Steps of both phases. The trainer saves every save_steps, and the last save must fall on the last step."""
    dur = int(hp.get("max_duration", 300))
    steps = int(hp.get("max_steps") or math.ceil(float(hp.get("epochs", 1)) * hours * 3600 / dur))
    save = min(int(hp.get("save_steps", 500)), steps)
    steps = math.ceil(steps / save) * save
    qat = int(hp.get("qat_steps", 1500))
    return {"max_duration": dur, "steps": steps, "save": save,
            "cooldown": max(1, min(int(hp.get("cooldown_steps", 1500)), steps)),
            "average": max(1, min(int(hp.get("average_last", 4)), steps // save)),
            "qat": qat, "qat_save": qat // 5 if qat % 5 == 0 and qat >= 500 else qat}


def write_mix(prepared: Path, weights: dict[str, float], work: Path) -> Path:
    """mix.json: {cut file: weight}. The trainer needs two sources at least, so a single one is listed twice."""
    files = {str(prepared / "train" / f"{g}.jsonl.gz"): w for g, w in weights.items()}
    if len(files) == 1:
        src, w = next(iter(files.items()))
        twin = work / "train-twin.jsonl.gz"
        shutil.copyfile(src, twin)
        files = {src: w / 2, str(twin): w / 2}
    path = work / "mix.json"
    path.write_text(json.dumps(files, indent=2), encoding="utf-8")
    return path


class Progress:
    """Trainer log lines -> contract metrics, status and slimmed checkpoints."""

    def __init__(self, rd: RunDir, cfg: RunConfig, rep, total: int):
        self.rd, self.cfg, self.rep, self.total, self.nan = rd, cfg, rep, total, NanGuard()
        self.step, self.offset, self.tag = 0, 0, ""

    def stage(self, offset: int, tag: str) -> None:
        self.offset, self.tag = offset, tag

    def line(self, s: str) -> None:
        got = tr.parse_line(s)
        if got is None:
            return
        if "val_loss" in got:
            self.rep.metric(self.step, "val", self.tag + "loss", got["val_loss"])
            return
        self.nan.feed(got["loss"])
        self.step = self.offset + got["batch"]
        self.rep.metric(self.step, "train", self.tag + "loss", got["avg_loss"])
        self.rep.metric(self.step, "train", self.tag + "learning_rate", got["lr"])
        self.rep.status(Phase.train, step=min(self.step, self.total), total_steps=self.total,
                        message="int4 training" if self.tag else "")


def _save_checkpoint(rd: RunDir, cfg: RunConfig, src: Path, step: int) -> None:
    """A trainer checkpoint as a contract checkpoint: the weights alone (0.25 GB of 1 GB), usable as init_from."""
    d = rd.checkpoints_dir / f"checkpoint-{step}"
    if (d / ".complete").exists():
        return
    tr.slim(src, d / "model.pt")
    write_init_meta(d, backend=BACKEND, base_model=cfg.base_model, method="full", format=FORMAT, step=step, config=cfg)
    mark_complete(d)
    prune_checkpoints(rd.checkpoints_dir, r"checkpoint-(\d+)", keep_checkpoints(cfg.hparams))


def _float_phase(rd, cfg, rep, p, work, prog, stop, stage) -> bool:
    """Full fine-tuning of the float32 weights. Resumes from the trainer's own last checkpoint."""
    exp, end = work / "float", tr.START_STEP + p["steps"]
    have = tr.float_checkpoints(exp) if cfg.resume else {}
    if have and max(have) >= end:
        return True
    if have:
        last = max(have)
        cmd, env, cwd = tr.resume_command(exp, last)
        prog.stage(last - tr.START_STEP, "")
        print(f"resuming from step {last - tr.START_STEP}", flush=True)
        done = tr.run(cmd, env=env, cwd=cwd, on_line=prog.line, stop=stop)
    else:
        shutil.rmtree(exp, ignore_errors=True)
        init = init_source(cfg, rd)
        base = stage.pop("base")
        src = init.path / "model.pt" if init else base
        start = work / f"start{src.suffix}"
        shutil.copyfile(src, start)   # a real file: run.py resolves the hub cache's link, whose target has no suffix
        cmd = tr.stage_command(exp=exp, init=start, start=tr.START_STEP, end=end, cooldown=p["cooldown"],
                               lr_scale=float(cfg.hparams.get("lr_scale", 0.1)), save_every=p["save"], qat=False, **stage)
        done = tr.run(cmd, on_line=prog.line, stop=stop)
    saved = tr.float_checkpoints(exp)
    if saved:
        last = max(saved)
        _save_checkpoint(rd, cfg, saved[last], last - tr.START_STEP)
    return done


def train(rd: RunDir, cfg: RunConfig, rep) -> int:
    m, snap, hp = MODELS[cfg.base_model], snapshot(cfg.base_model), cfg.hparams
    stop = StopFlag().install()
    prepared, work = Path(train_ref(rd)["path"]), rd.path / "work"
    groups = json.loads((prepared / "groups.json").read_text(encoding="utf-8"))
    weights = mix_weights(groups, hp.get("mix_weights") or {})
    p = plan(hp, sum(groups[g]["hours"] * min(1.0, float((hp.get("mix_weights") or {}).get(g, 1.0))) for g in weights))
    print(f"plan: {p}; mix: { {g: round(w, 4) for g, w in weights.items()} }", flush=True)
    tok = tr.copy_tokenizer(snap, m.folder, m.tokenizer, m.lang, work / "tokenizer")
    mix, dev = write_mix(prepared, weights, work), work / "dev.jsonl.gz"
    head_cuts(prepared / "val.jsonl.gz", dev, max_val_samples(hp))
    code = tr.copy_trainer(snap, work / "trainer", valid_steps=p["save"], overrides={
        "keep-last-k": p["average"] + 1, "average-period": min(100, p["save"]), "seed": cfg.seed, "num-workers": 8})
    total = p["steps"] + p["qat"]
    prog = Progress(rd, cfg, rep, total)
    stage = dict(trainer=code, tok=tok, mix=mix, dev=dev, lang=m.lang, max_duration=p["max_duration"])

    averaged = work / "average.pt"
    if not (cfg.resume and averaged.is_file()):
        if not _float_phase(rd, cfg, rep, p, work, prog, stop,
                            {**stage, "base": snap / m.folder / "model.safetensors"}):
            return 143
        last = dict(list(tr.float_checkpoints(work / "float").items())[-p["average"]:])
        parts = [tr.slim(f, work / "parts" / f"{s}.pt") for s, f in last.items()]
        print(f"averaging steps {[s - tr.START_STEP for s in last]}", flush=True)
        tr.average(code, parts, work / "average.tmp.pt", max(last))
        os.replace(work / "average.tmp.pt", averaged)
        shutil.rmtree(work / "parts", ignore_errors=True)
        shutil.rmtree(work / "float", ignore_errors=True)   # 1 GB per checkpoint; the average is what goes on

    int4 = averaged
    if p["qat"]:
        start = tr.START_STEP + p["steps"]
        exp = work / "qat"
        shutil.rmtree(exp, ignore_errors=True)   # short: a resumed run repeats it
        prog.stage(p["steps"], "int4_")
        cmd = tr.stage_command(exp=exp, init=averaged, start=start, end=start + p["qat"], cooldown=p["qat"],
                               lr_scale=float(hp.get("qat_lr_scale", 0.105)), save_every=p["qat_save"], qat=True, **stage)
        if not tr.run(cmd, on_line=prog.line, stop=stop):
            return 143
        int4 = tr.slim(exp / f"checkpoint-{start + p['qat']}.pt", work / "int4.pt")

    final = rd.checkpoints_dir / "final"
    shutil.rmtree(final, ignore_errors=True)
    final.mkdir(parents=True)
    tr.export_tzf(code, int4, tok, m.lang, final / "model.tzf.gz")
    shutil.copyfile(averaged, final / "model.pt")   # the float average: what a later run should start from
    write_init_meta(final, backend=BACKEND, base_model=cfg.base_model, method="full", format=FORMAT, step=p["steps"],
                    config=cfg)
    mark_complete(final)
    for d in ("float", "qat", "parts"):
        shutil.rmtree(work / d, ignore_errors=True)
    for f in ("average.pt", "int4.pt"):
        (work / f).unlink(missing_ok=True)
    rep.status(Phase.train, step=total, total_steps=total)
    return 0


# ---- eval --------------------------------------------------------------------------------------------------------

def eval(rd: RunDir, cfg: RunConfig, rep) -> int:  # noqa: A001  (phase handler name looked up by phases._dispatch)
    """WER/CER of the exported int4 model in the native library. Baseline: the init run's model, else the shipped one."""
    from .engine import Recognizer

    final = rd.checkpoints_dir / "final"
    if not (final / ".complete").exists():
        raise RuntimeError(f"no completed final checkpoint at {final}")
    m, snap = MODELS[cfg.base_model], snapshot(cfg.base_model)
    do_baseline, max_samples = eval_opts(cfg)
    rows = eval_rows(cfg)

    def score(model: Path, prefix: str) -> dict[str, float]:
        rec = Recognizer(model, snap / VAD_FILE, m.lang)
        try:
            return run_asr_eval(rd, rep, rows, rec.transcribe_files, prefix=prefix, batch_size=128,
                                max_samples=max_samples)
        finally:
            rec.close()

    tuned = score(final / "model.tzf.gz", "")
    base: dict[str, float] = {}
    if do_baseline:
        ds, _ = eval_ds(cfg)
        own = rd.init_dir / "model.tzf.gz"   # present when the run started from another run's final checkpoint
        key: dict = {"max_samples": max_samples or ASR_MAX_SAMPLES, "backend": BACKEND, "revision": m.revision}
        if cfg.init_from is not None:
            key["init"] = [cfg.init_from.source_run, cfg.init_from.checkpoint]
        base = baseline_metrics(cfg, ds, key, lambda: {
            k.removeprefix("base/"): v for k, v in score(own if own.is_file() else snap / m.packed, "base/").items()})
    merge_results(rd, tuned, base)
    return 0


# ---- export ------------------------------------------------------------------------------------------------------

def export(rd: RunDir, cfg: RunConfig, rep) -> int:
    def tzf(out: Path):
        final = rd.checkpoints_dir / "final"
        if not (final / ".complete").exists():
            raise RuntimeError(f"no completed final checkpoint at {final}")
        shutil.copy2(final / "model.tzf.gz", out / "model.tzf.gz")
        shutil.copyfile(snapshot(cfg.base_model) / VAD_FILE, out / Path(VAD_FILE).name)
        return [dir_artifact(rd, "tzf", out, "tinyasr")]

    return export_all(rd, cfg, rep, {"tzf": tzf})
