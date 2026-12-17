"""Train phase: step checkpoints, start weights, the train_fish flow with a fake runner, the runner glue. The last test
runs a real (CPU) Lightning trainer through train_fish, stop and resume (needs torch + lightning: VM backend venv).
The heavy tests need the VM GPU and the s2-pro weights."""
import os
import types
from pathlib import Path

import pytest

from app.core.backend_kit import Reporter, read_init_meta, write_init_meta
from app.core.contract import InitRef, read_config, read_metrics, read_prepared_refs, write_prepared_refs

from mlops_backend import runner
from mlops_backend import train as tr

MODEL = "fishaudio/s2-pro"


def _cfg(run_dir, hp=None, **over):
    rd = run_dir("tts", MODEL, hp or {}, **over)
    return rd, read_config(rd)


class FakeTrainer:
    def __init__(self, step=0):
        self.global_step = step
        self.callback_metrics = {}
        self.should_stop = False
        self.sanity_checking = False
        self.saved = []

    def save_checkpoint(self, path):
        self.saved.append(Path(path))
        Path(path).write_bytes(b"lora")


def _prep(rd, tmp_path, val=True):
    prep = tmp_path / "prep"
    for split in ("train", "val") if val else ("train",):
        (prep / split / "protos").mkdir(parents=True)
        (prep / split / "protos" / "00000000.protos").write_bytes(b"p")
    write_prepared_refs(rd, [{"role": "train", "path": str(prep), "counts": {"train": 4, "val": 1}}])
    return prep


# ---- step checkpoints ----------------------------------------------------------------------------------------------

def test_write_step_ckpt_layout_and_prune(run_dir, monkeypatch):
    rd, cfg = _cfg(run_dir, {"keep_checkpoints": 2})
    order = []
    real_mark = tr.mark_complete
    monkeypatch.setattr(tr, "mark_complete", lambda d: (order.append(sorted(p.name for p in d.iterdir())),
                                                        real_mark(d)))
    t = FakeTrainer()
    for step in (2, 4, 6):
        d = tr.write_step_ckpt(rd, cfg, t, step)
        assert d == rd.checkpoints_dir / f"checkpoint-{step}"
    assert sorted(p.name for p in rd.checkpoints_dir.iterdir()) == ["checkpoint-4", "checkpoint-6"]
    d = rd.checkpoints_dir / "checkpoint-6"
    assert (d / "lora.ckpt").read_bytes() == b"lora" and (d / ".complete").exists()
    meta = read_init_meta(d)
    assert meta == {"backend": "fish", "base_model": MODEL, "method": "lora", "format": "fish-lora", "step": 6}
    assert (d / "training_config.json").is_file()
    assert ".complete" not in order[-1] and {"lora.ckpt", "init_meta.json"} <= set(order[-1])


# ---- start weights -------------------------------------------------------------------------------------------------

def _init(cfg, fmt):
    return cfg.model_copy(update={"init_from": InitRef(path="x", source_run="r0", checkpoint="final",
                                                       method="lora", format=fmt)})


def test_start_weights_base_without_init(run_dir, tmp_path, monkeypatch):
    rd, cfg = _cfg(run_dir)
    monkeypatch.setattr(tr, "base_dir", lambda: tmp_path)
    assert tr.start_weights(rd, cfg) == tmp_path


def test_start_weights_formats(run_dir):
    rd, cfg = _cfg(run_dir)
    rd.init_dir.mkdir(parents=True, exist_ok=True)
    write_init_meta(rd.init_dir, backend="fish", base_model=MODEL, method="lora", format="fish-merged", step=5)
    assert tr.start_weights(rd, _init(cfg, "fish-merged")) == rd.init_dir
    write_init_meta(rd.init_dir, backend="fish", base_model=MODEL, method="lora", format="fish-lora", step=5)
    with pytest.raises(ValueError, match="init checkpoint is a LoRA checkpoint; use 'final'"):
        tr.start_weights(rd, _init(cfg, "fish-lora"))
    write_init_meta(rd.init_dir, backend="chatterbox", base_model=MODEL, method="full", format="chatterbox-t3",
                    step=5)
    with pytest.raises(ValueError, match="unsupported init checkpoint format 'chatterbox-t3'"):
        tr.start_weights(rd, _init(cfg, "chatterbox-t3"))


def test_start_weights_ignore_resume(run_dir, tmp_path, monkeypatch):
    # a resume starts from the same weights (the base here); the LoRA checkpoint goes to trainer.fit(ckpt_path)
    rd, cfg = _cfg(run_dir, resume=True)
    d = tr.step_dir(rd, 10)
    d.mkdir(parents=True)
    write_init_meta(d, backend="fish", base_model=MODEL, method="lora", format="fish-lora", step=10)
    (d / ".complete").write_text("")
    monkeypatch.setattr(tr, "base_dir", lambda: tmp_path)
    assert tr.start_weights(rd, cfg) == tmp_path


# ---- train_fish with a fake runner ---------------------------------------------------------------------------------

def _fake_fit(calls, steps=None, stop_at=None, metrics=None):
    """A runner.fit that drives the platform callback through optimizer steps start+1 .. max_steps."""

    def fit(overrides, callbacks, ckpt_path):
        calls.append({"overrides": list(overrides), "ckpt_path": ckpt_path,
                      "alloc": os.environ.get("PYTORCH_CUDA_ALLOC_CONF")})
        (cb,) = callbacks
        kv = dict(o.split("=", 1) for o in overrides if "=" in o)
        total = int(kv["trainer.max_steps"])
        start = int(Path(ckpt_path).parent.name.split("-")[1]) if ckpt_path else 0
        t = FakeTrainer(start)
        cb.on_train_start(t, None)
        for step in range(start + 1, (steps or total) + 1):
            if stop_at is not None and step == stop_at:
                cb.stop.requested = True
            t.global_step = step
            t.callback_metrics = dict(metrics or {"train/loss": 1.0})
            cb.on_train_batch_end(t, None, None, None, 0)
            if t.should_stop:
                break
        return t, object()

    return fit


@pytest.fixture
def flow(run_dir, tmp_path, monkeypatch):
    """train_fish with no GPU, no weights and a fake runner; returns (make, calls, finals)."""
    calls, finals, order = [], [], []
    start = tmp_path / "s2-pro"
    start.mkdir()
    monkeypatch.setattr(tr, "require_cuda", lambda: order.append("cuda"))
    monkeypatch.setattr(tr, "start_weights", lambda rd, cfg: start)
    monkeypatch.setattr(tr, "free_memory", lambda: None)
    monkeypatch.setattr(tr, "_write_final", lambda rd, cfg, base, lora_ckpt, step:
                        finals.append((base, lora_ckpt, step)))
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    def make(hp=None, val=True, **over):
        rd, cfg = _cfg(run_dir, {"max_steps": 6, "save_steps": 4, **(hp or {})}, **over)
        _prep(rd, tmp_path, val=val)
        return rd, cfg

    return make, calls, finals, start, order


def test_train_fish_fresh_run_merges_the_last_step(flow, monkeypatch):
    make, calls, finals, start, order = flow
    rd, cfg = make()
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls))
    assert tr.train_fish(rd, cfg, _Rep()) == 0
    prep = Path(read_prepared_refs(rd)[0]["path"])
    (call,) = calls
    assert call["ckpt_path"] is None and call["alloc"] == "expandable_segments:True"
    kv = dict(o.split("=", 1) for o in call["overrides"] if "=" in o)
    assert kv["pretrained_ckpt_path"] == f"'{start.as_posix()}'"
    assert kv["train_dataset.proto_files"] == f"['{(prep / 'train' / 'protos').as_posix()}']"
    assert kv["val_dataset.proto_files"] == f"['{(prep / 'val' / 'protos').as_posix()}']"
    assert kv["paths.run_dir"] == f"'{(rd.path / 'work' / 'fish').as_posix()}'"
    assert "trainer.limit_val_batches" not in kv
    last = rd.checkpoints_dir / "checkpoint-6"
    assert finals == [(start, last / "lora.ckpt", 6)]
    assert sorted(p.name for p in rd.checkpoints_dir.iterdir()) == ["checkpoint-4", "checkpoint-6"]
    assert order == ["cuda"]


def test_train_fish_without_val_split(flow, monkeypatch):
    make, calls, finals, *_ = flow
    rd, cfg = make(val=False)
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls))
    assert tr.train_fish(rd, cfg, _Rep()) == 0
    kv = dict(o.split("=", 1) for o in calls[0]["overrides"] if "=" in o)
    assert kv["trainer.limit_val_batches"] == "0"


def test_train_fish_resume_passes_the_latest_lora_checkpoint(flow, monkeypatch):
    make, calls, finals, start, _ = flow
    rd, cfg = make(resume=True)
    for step in (2, 4):
        d = tr.step_dir(rd, step)
        d.mkdir(parents=True)
        (d / "lora.ckpt").write_bytes(b"x")
        (d / ".complete").write_text("")
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls))
    assert tr.train_fish(rd, cfg, _Rep()) == 0
    assert calls[0]["ckpt_path"] == rd.checkpoints_dir / "checkpoint-4" / "lora.ckpt"
    assert finals == [(start, rd.checkpoints_dir / "checkpoint-6" / "lora.ckpt", 6)]


def test_train_fish_without_resume_ignores_old_checkpoints(flow, monkeypatch):
    make, calls, *_ = flow
    rd, cfg = make()
    d = tr.step_dir(rd, 4)
    d.mkdir(parents=True)
    (d / "lora.ckpt").write_bytes(b"x")
    (d / ".complete").write_text("")
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls))
    tr.train_fish(rd, cfg, _Rep())
    assert calls[0]["ckpt_path"] is None


def test_train_fish_stop_saves_and_exits_143(flow, monkeypatch):
    make, calls, finals, *_ = flow
    rd, cfg = make()
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls, stop_at=3))
    assert tr.train_fish(rd, cfg, _Rep()) == 143
    assert finals == []
    d = rd.checkpoints_dir / "checkpoint-3"
    assert (d / ".complete").exists() and (d / "lora.ckpt").is_file()


def test_train_fish_saves_the_last_step_when_fit_ended_between_saves(flow, monkeypatch):
    make, calls, finals, start, _ = flow
    rd, cfg = make()
    fake = _fake_fit(calls, steps=5)  # e.g. the trainer stopped itself at step 5
    monkeypatch.setattr(tr.runner, "fit", fake)
    assert tr.train_fish(rd, cfg, _Rep()) == 0
    assert finals == [(start, rd.checkpoints_dir / "checkpoint-5" / "lora.ckpt", 5)]
    assert (rd.checkpoints_dir / "checkpoint-5" / ".complete").exists()


def test_train_fish_needs_cuda_before_anything_loads(flow, monkeypatch):
    make, calls, *_ = flow
    rd, cfg = make()

    def no_cuda():
        raise RuntimeError("Fish S2 Pro fine-tuning needs a CUDA GPU")

    monkeypatch.setattr(tr, "require_cuda", no_cuda)
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls))
    with pytest.raises(RuntimeError, match="CUDA"):
        tr.train_fish(rd, cfg, _Rep())
    assert calls == []


def test_train_fish_needs_train_protos(flow, monkeypatch, tmp_path):
    make, calls, *_ = flow
    rd, cfg = make()
    for p in (tmp_path / "prep" / "train" / "protos").iterdir():
        p.unlink()
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls))
    with pytest.raises(RuntimeError, match="no .protos files"):
        tr.train_fish(rd, cfg, _Rep())


def test_metrics_written_through_the_reporter(flow, monkeypatch):
    make, calls, *_ = flow
    rd, cfg = make()
    monkeypatch.setattr(tr.runner, "fit", _fake_fit(calls, metrics={"train/loss": 2.0, "train/top_5_accuracy": 0.5}))
    tr.train_fish(rd, cfg, Reporter(rd))
    ms, _ = read_metrics(rd)
    assert {(m.step, m.name) for m in ms if m.split == "train"} >= {(1, "loss"), (6, "loss"), (6, "top5_acc")}


class _Rep:
    def status(self, *a, **k):
        pass

    def metric(self, *a, **k):
        pass


def test_fish_module_exposes_train():
    from mlops_backend import fish

    assert fish.train is tr.train_fish


# ---- runner glue (fakes) -------------------------------------------------------------------------------------------

class _Cfg(dict):
    __getattr__ = dict.__getitem__


def test_runner_fit_order_cwd_and_trainer_kwargs(tmp_path, monkeypatch):
    up = tmp_path / "upstream"
    up.mkdir()
    events = []
    monkeypatch.setattr(runner, "upstream_dir", lambda: up)
    monkeypatch.setattr(runner, "apply_patches", lambda: events.append("patches"))
    monkeypatch.setattr(runner, "_setup", lambda cfg: events.append(("setup", cfg.get("seed"))))
    cwd = os.getcwd()

    class Trainer:
        def __init__(self, **kw):
            self.kw = kw

        def fit(self, model, datamodule, ckpt_path):
            events.append(("fit", model, datamodule, ckpt_path, Path(os.getcwd()).resolve()))

    def compose(overrides):
        events.append(("compose", list(overrides)))
        return _Cfg(data="D", model="M", trainer="T", seed=3)

    def instantiate(node, **kw):
        events.append(("inst", node))
        return Trainer(**kw) if node == "T" else node + "!"

    cb = object()
    trainer, model = runner.fit(["a=1"], [cb], tmp_path / "c.ckpt", compose=compose, instantiate=instantiate)
    assert model == "M!"
    assert trainer.kw == {"callbacks": [cb], "logger": False, "enable_checkpointing": False}
    assert events[0] == "patches" and events[1] == ("compose", ["a=1"]) and events[2] == ("setup", 3)
    assert [e[1] for e in events if e[0] == "inst"] == ["D", "M", "T"]
    fit = events[-1]
    assert fit[1:4] == ("M!", "D!", str(tmp_path / "c.ckpt")) and fit[4] == up.resolve()
    assert os.getcwd() == cwd


def test_runner_fit_restores_cwd_on_error(tmp_path, monkeypatch):
    up = tmp_path / "upstream"
    up.mkdir()
    monkeypatch.setattr(runner, "upstream_dir", lambda: up)
    monkeypatch.setattr(runner, "apply_patches", lambda: None)
    monkeypatch.setattr(runner, "_setup", lambda cfg: None)
    cwd = os.getcwd()

    def instantiate(node, **kw):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        runner.fit([], [], None, compose=lambda o: _Cfg(data="D", model="M", trainer="T"), instantiate=instantiate)
    assert os.getcwd() == cwd


# ---- real Lightning on CPU: stop, then resume (VM backend venv) ---------------------------------------------------

def test_lightning_stop_then_resume_continues_at_step_n(flow, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    L = pytest.importorskip("lightning")
    from torch import nn

    make, _, finals, start, _ = flow
    seen = []

    class Stream(torch.utils.data.IterableDataset):
        def __iter__(self):
            g = torch.Generator().manual_seed(0)
            while True:
                x = torch.randn(2, generator=g)
                yield x, x.sum().reshape(1)

    class Data(L.LightningDataModule):
        def train_dataloader(self):
            return torch.utils.data.DataLoader(Stream(), batch_size=2)

        def val_dataloader(self):
            return torch.utils.data.DataLoader(Stream(), batch_size=2)

    class Tiny(L.LightningModule):
        strict_loading = False  # as patched TextToSemantic: LoRA-only checkpoints

        def __init__(self, stop_after=None):
            super().__init__()
            self.base = nn.Linear(2, 1)
            self.base.requires_grad_(False)
            self.lora_w = nn.Parameter(torch.zeros(2, 1))
            self.stop_after = stop_after

        def _loss(self, batch):
            x, y = batch
            return ((self.base(x) + x @ self.lora_w - y) ** 2).mean()

        def training_step(self, batch, i):
            loss = self._loss(batch)
            self.log("train/loss", loss, on_step=True, on_epoch=False)
            return loss

        def validation_step(self, batch, i):
            self.log("val/loss", self._loss(batch), on_step=False, on_epoch=True)

        def configure_optimizers(self):
            opt = torch.optim.AdamW([self.lora_w], lr=1e-2)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}

        def on_train_start(self):
            opt = self.trainer.optimizers[0]
            seen.append((self.trainer.global_step, {int(s["step"]) for s in opt.state.values()}))

        def on_train_batch_end(self, outputs, batch, i):
            if self.stop_after is not None and self.trainer.global_step == self.stop_after:
                for cb in self.trainer.callbacks:
                    if hasattr(cb, "stop"):
                        cb.stop.requested = True

        def on_save_checkpoint(self, checkpoint):  # patched upstream: LoRA keys only, optimizer state kept
            sd = checkpoint["state_dict"]
            for k in [k for k in sd if "lora" not in k]:
                sd.pop(k)

    up = tmp_path / "upstream"
    up.mkdir()
    monkeypatch.setattr(runner, "upstream_dir", lambda: up)
    monkeypatch.setattr(runner, "apply_patches", lambda: None)

    def run(rd, cfg, stop_after):
        def compose(overrides):
            kv = dict(o.split("=", 1) for o in overrides if "=" in o)
            return _Cfg(data="D", model="M", trainer=kv, seed=1)

        def instantiate(node, **kw):
            if node == "D":
                return Data()
            if node == "M":
                return Tiny(stop_after)
            return L.Trainer(accelerator="cpu", devices=1, max_steps=int(node["trainer.max_steps"]),
                             accumulate_grad_batches=int(node["trainer.accumulate_grad_batches"]),
                             val_check_interval=int(node["trainer.val_check_interval"]), limit_val_batches=2,
                             check_val_every_n_epoch=None, enable_progress_bar=False, enable_model_summary=False,
                             default_root_dir=str(tmp_path / "pl"), **kw)

        monkeypatch.setattr(runner, "compose_config", compose)
        monkeypatch.setattr(runner, "_hydra_instantiate", instantiate)
        return tr.train_fish(rd, cfg, Reporter(rd))

    rd, cfg = make({"max_steps": 6, "save_steps": 2, "grad_accum": 2})
    assert run(rd, cfg, stop_after=2) == 143
    ck = rd.checkpoints_dir / "checkpoint-3"
    assert (ck / ".complete").exists() and finals == []
    saved = torch.load(ck / "lora.ckpt", map_location="cpu", weights_only=False)
    assert set(saved["state_dict"]) == {"lora_w"} and saved["optimizer_states"] and saved["global_step"] == 3

    assert run(rd, cfg.model_copy(update={"resume": True}), stop_after=None) == 0
    assert seen[0][0] == 0 and seen[1] == (3, {3})  # resumed at step 3 with AdamW's state (3 steps taken)
    assert finals == [(start, rd.checkpoints_dir / "checkpoint-6" / "lora.ckpt", 6)]
    ms, _ = read_metrics(rd)
    assert {m.step for m in ms if m.split == "train" and m.name == "loss"} == {1, 2, 3, 4, 5, 6}
    assert any(m.split == "val" and m.name == "loss" for m in ms)


# ---- heavy (GPU VM only) ------------------------------------------------------------------------------------------

HEAVY_HP = {"max_steps": 20, "save_steps": 10, "max_length": 1024, "batch_size": 1, "grad_accum": 1,
            "warmup_steps": 0, "prepare": {"min_seconds": 0.1, "max_skip_share": 1.0}}
HEAVY_TEXTS = ["আমি ভাত খাই।", "তুমি কোথায় যাও?", "আজ বৃষ্টি হবে।", "ধন্যবাদ।"]


@pytest.mark.heavy
def test_train_20_steps(run_dir):
    """GPU VM, fish-speech checkout and the s2-pro weights (FISH_BASE_DIR or the HF cache): prepare the tiny dataset,
    20 steps at max_length 1024 with a save every 10: exit 0, final/.complete and a finite val loss."""
    from mlops_backend import fish

    rd = run_dir("tts", MODEL, HEAVY_HP, seconds=2.0, texts=HEAVY_TEXTS)
    cfg = read_config(rd)
    rep = Reporter(rd)
    assert fish.prepare(rd, cfg, rep) == 0
    assert fish.train(rd, cfg, rep) == 0
    assert (rd.checkpoints_dir / "final" / ".complete").exists()
    ms, _ = read_metrics(rd)
    val = [m.value for m in ms if m.split == "val" and m.name == "loss"]
    assert val and all(v == v and v < float("inf") for v in val)


@pytest.mark.heavy
def test_train_stop_after_checkpoint_10_then_resume_to_20(run_dir, monkeypatch):
    """GPU VM: a stop requested right after checkpoint-10 exits 143 with a complete checkpoint; resume reaches 20."""
    from mlops_backend import fish

    rd = run_dir("tts", MODEL, HEAVY_HP, seconds=2.0, texts=HEAVY_TEXTS)
    cfg = read_config(rd)
    rep = Reporter(rd)
    assert fish.prepare(rd, cfg, rep) == 0
    orig = tr.make_platform_callback

    def stopping(rep_, stop, total, writer, save_steps, **kw):
        def write(trainer, step):
            writer(trainer, step)
            if step == 10:
                stop.requested = True

        return orig(rep_, stop, total, write, save_steps, **kw)

    monkeypatch.setattr(tr, "make_platform_callback", stopping)
    assert fish.train(rd, cfg, rep) == 143
    from app.core.backend_kit import latest_checkpoint

    last = latest_checkpoint(rd)
    assert last is not None and int(last.name.split("-")[1]) >= 10
    monkeypatch.setattr(tr, "make_platform_callback", orig)
    assert fish.train(rd, cfg.model_copy(update={"resume": True}), rep) == 0
    assert read_init_meta(rd.checkpoints_dir / "final")["step"] == 20
