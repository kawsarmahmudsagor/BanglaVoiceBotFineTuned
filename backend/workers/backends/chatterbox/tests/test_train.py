"""Train phase: loss math, batches, trainer args, final layout, warm start (light: CPU torch, no kit, no network;
the heavy-marked test needs the VM GPU)."""
import json
import types

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from app.core.backend_kit import read_init_meta  # noqa: E402
from app.core.contract import InitRef, read_config, write_prepared_refs  # noqa: E402

from mlops_backend import train as tr  # noqa: E402

MODEL = "BosonLab/chatterbox-bangla"


def _cfg(run_dir, hp=None, **over):
    rd = run_dir("tts", MODEL, hp or {}, **over)
    return rd, read_config(rd)


# ---- loss ----------------------------------------------------------------------------------------------------------

class FakeT3(nn.Module):
    """Returns the given logits; records what forward received."""

    def __init__(self, text_logits, speech_logits):
        super().__init__()
        self.text_logits, self.speech_logits = text_logits, speech_logits
        self.w = nn.Parameter(torch.zeros(1))
        self.seen = {}

    def forward(self, *, t3_cond, text_tokens, text_token_lens, speech_tokens, speech_token_lens, training=False):
        self.seen = {"t3_cond": t3_cond, "training": training}
        return types.SimpleNamespace(text_logits=self.text_logits, speech_logits=self.speech_logits)


def _cond(**kw):
    return kw


V = 8


def _logits(tokens, lens, masked, wrong=None):
    """Logits predicting tokens[:, t + 1] at position t: right where unmasked, a wrong class where masked
    (masked(b, t) -> bool). wrong={(b, t)} flips those unmasked positions to a wrong class."""
    B, T = tokens.shape
    out = torch.zeros(B, T, V)
    for b in range(B):
        for t in range(T - 1):
            label = int(tokens[b, t + 1])
            bad = masked(b, t) or (wrong is not None and (b, t) in wrong)
            out[b, t, (label + 1) % V if bad else label] = 50.0
    return out


def _batch(prompt_width=2):
    text = torch.tensor([[1, 2, 3, 0], [1, 4, 0, 0]])
    text_lens = torch.tensor([4, 3])
    speech = torch.tensor([[5, 1, 2, 3, 6], [5, 4, 6, 0, 0]])
    speech_lens = torch.tensor([5, 3])
    return {"text_tokens": text, "text_token_lens": text_lens, "speech_tokens": speech,
            "speech_token_lens": speech_lens, "speaker_emb": torch.ones(2, 4),
            "prompt_tokens": torch.ones(2, prompt_width, dtype=torch.long)}


def _masks(b, prompt_width=2):
    text_mask = lambda i, t: t >= int(b["text_token_lens"][i]) - 1  # noqa: E731
    speech_mask = lambda i, t: t >= int(b["speech_token_lens"][i]) - 1 or t < prompt_width  # noqa: E731
    return text_mask, speech_mask


def test_loss_masks_prompt_and_padding():
    b = _batch()
    tm, sm = _masks(b)
    t3 = FakeT3(_logits(b["text_tokens"], b["text_token_lens"], tm),
                _logits(b["speech_tokens"], b["speech_token_lens"], sm))
    loss, rest = tr.T3Loss(t3, cond_cls=_cond)(**b)
    assert rest is None
    assert float(loss) < 1e-6
    # the conditioning the kit's wrapper builds: emotion_adv 0.5 per item, the batch's speaker_emb / prompt_tokens
    cond = t3.seen["t3_cond"]
    assert t3.seen["training"] is True
    assert torch.equal(cond["emotion_adv"], 0.5 * torch.ones(2, 1, 1))
    assert cond["speaker_emb"] is b["speaker_emb"] and cond["cond_prompt_speech_tokens"] is b["prompt_tokens"]
    # item 0, speech position 2 is past the prompt width and inside its length: flipping it raises the loss
    t3.speech_logits = _logits(b["speech_tokens"], b["speech_token_lens"], sm, wrong={(0, 2)})
    assert float(tr.T3Loss(t3, cond_cls=_cond)(**b)[0]) > 1.0


def test_text_and_speech_losses_add():
    b = _batch()
    tm, sm = _masks(b)
    good_t = _logits(b["text_tokens"], b["text_token_lens"], tm)
    good_s = _logits(b["speech_tokens"], b["speech_token_lens"], sm)
    bad_t = _logits(b["text_tokens"], b["text_token_lens"], tm, wrong={(0, 0)})
    bad_s = _logits(b["speech_tokens"], b["speech_token_lens"], sm, wrong={(0, 3)})
    lt = float(tr.T3Loss(FakeT3(bad_t, good_s), cond_cls=_cond)(**b)[0])
    ls = float(tr.T3Loss(FakeT3(good_t, bad_s), cond_cls=_cond)(**b)[0])
    both = float(tr.T3Loss(FakeT3(bad_t, bad_s), cond_cls=_cond)(**b)[0])
    assert lt > 1.0 and ls > 1.0
    assert both == pytest.approx(lt + ls, rel=1e-4)


def test_loss_finite_when_every_speech_target_is_in_the_prompt():
    # clips no longer than the prompt: the prompt width covers every speech target. The kit's mean CE is NaN
    # there (0 / 0); the loss must be the text CE alone.
    b = _batch(prompt_width=6)
    tm, sm = _masks(b, prompt_width=6)
    bad_t = _logits(b["text_tokens"], b["text_token_lens"], tm, wrong={(0, 0)})
    speech = _logits(b["speech_tokens"], b["speech_token_lens"], sm)
    loss = tr.T3Loss(FakeT3(bad_t, speech), cond_cls=_cond)(**b)[0]
    assert torch.isfinite(loss)
    text_only = torch.nn.functional.cross_entropy(
        bad_t[:, :-1, :].transpose(1, 2),
        b["text_tokens"][:, 1:].masked_fill(
            torch.arange(3)[None, :] >= (b["text_token_lens"][:, None] - 1), -100),
        ignore_index=-100)
    assert float(loss) == pytest.approx(float(text_only), rel=1e-5) and float(loss) > 1.0


def test_gradient_checkpointing_reaches_tfmr_through_lora():
    pytest.importorskip("peft")
    from mlops_backend.lora import apply_lora, lora_settings

    seen = {}

    class Tfmr(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            seen["kwargs"] = gradient_checkpointing_kwargs

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.tfmr = Tfmr()

    peft_t3 = apply_lora(Tiny(), lora_settings({"lora": {"target_modules": ["q_proj"]}}))
    tr.T3Loss(peft_t3, cond_cls=_cond).gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    assert seen["kwargs"] == {"use_reentrant": False}


# ---- dataset / collate ----------------------------------------------------------------------------------------------

def _write_split(d, n=3):
    d.mkdir(parents=True, exist_ok=True)
    index = []
    for i in range(n):
        sid = f"s{i}"
        torch.save({"text_tokens": torch.tensor([10 + i] * (i + 1), dtype=torch.int32),
                    "speech_tokens": torch.tensor([7] * (i + 2) + [6562]),
                    "speaker_emb": torch.ones(256),
                    "prompt_tokens": torch.full((5,), 3, dtype=torch.int32)}, d / f"{sid}.pt")
        index.append({"sample_id": sid, "speaker": "spk", "text": "t", "duration": 1.0})
    (d / "index.json").write_text(json.dumps(index), encoding="utf-8")
    return d


def test_dataset_adds_sot_eot(tmp_path):
    ds = tr.PtDataset(_write_split(tmp_path / "train"), 0.0, 0)
    assert len(ds) == 3
    item = ds[1]
    assert item["text_tokens"].tolist() == [255, 11, 11, 0]
    assert item["text_tokens"].dtype == torch.long and item["prompt_tokens"].dtype == torch.long
    assert item["speech_tokens"].tolist() == [7, 7, 7, 6562]
    assert len(ds.select([0, 2])) == 2 and ds.select([2])[0]["text_tokens"].tolist() == [255, 12, 12, 12, 0]


def test_cond_dropout_zero_and_one(tmp_path):
    split = _write_split(tmp_path / "train")
    for item in (tr.PtDataset(split, 1.0, 0)[i] for i in range(3)):
        assert torch.count_nonzero(item["speaker_emb"]) == 0
        assert torch.equal(item["prompt_tokens"], torch.tensor([0]))
    for item in (tr.PtDataset(split, 0.0, 0)[i] for i in range(3)):
        assert torch.equal(item["speaker_emb"], torch.ones(256))
        assert item["prompt_tokens"].tolist() == [3] * 5


def test_collate_pads_and_lengths(tmp_path):
    split = _write_split(tmp_path / "train")
    items = [tr.PtDataset(split, 0.0, 0)[i] for i in range(2)]
    items[1]["prompt_tokens"] = torch.zeros(1, dtype=torch.long)  # a dropped-out item
    b = tr.collate(items)
    assert set(b) == {"text_tokens", "text_token_lens", "speech_tokens", "speech_token_lens", "speaker_emb",
                      "prompt_tokens"}
    assert b["text_tokens"].tolist() == [[255, 10, 0, 0], [255, 11, 11, 0]]
    assert b["text_token_lens"].tolist() == [3, 4]
    assert b["speech_tokens"].tolist() == [[7, 7, 6562, 0], [7, 7, 7, 6562]]
    assert b["speech_token_lens"].tolist() == [3, 4]
    assert b["speaker_emb"].shape == (2, 256)
    assert b["prompt_tokens"].tolist() == [[3] * 5, [0] * 5]


# ---- trainer args / meta -------------------------------------------------------------------------------------------

def _refs(rd, path, n_train=64):
    write_prepared_refs(rd, [{"role": "train", "path": str(path), "counts": {"train": n_train, "val": 1}}])


def test_trainer_args_overrides(run_dir, tmp_path):
    rd, cfg = _cfg(run_dir, {"epochs": 1})
    _refs(rd, tmp_path / "prep")
    a = tr.chatterbox_trainer_args(cfg, rd)
    assert a["save_steps"] == 500 and a["eval_steps"] == 500
    assert a["gradient_checkpointing"] is True
    assert a["gradient_checkpointing_kwargs"] == {"use_reentrant": False}
    assert a["optim"] == "adamw_torch" and a["warmup_steps"] == 0
    assert a["per_device_train_batch_size"] == 16 and a["gradient_accumulation_steps"] == 2
    assert a["bf16"] is True and a["report_to"] == [] and a["remove_unused_columns"] is False
    assert a["prediction_loss_only"] is True and a["label_names"] == ["speech_tokens"]
    assert tr.train_total_steps(cfg, rd) == 2  # 64 rows / (16 x 2) per step, 1 epoch
    rd2, cfg2 = _cfg(run_dir, {"max_steps": 30, "save_steps": 10, "batch_size": 4, "grad_accum": 1,
                               "warmup_steps": 5})
    a2 = tr.chatterbox_trainer_args(cfg2, rd2)
    assert a2["save_steps"] == 10 and a2["eval_steps"] == 10 and a2["max_steps"] == 30
    assert a2["per_device_train_batch_size"] == 4 and a2["warmup_steps"] == 5


def test_checkpoint_meta_format_by_method(run_dir, tmp_path):
    for method, fmt in (("full", "chatterbox-t3"), ("lora", "chatterbox-lora-adapter")):
        _, cfg = _cfg(run_dir, method={"type": method})
        d = tmp_path / method
        d.mkdir()
        tr.write_ckpt_meta(d, cfg, 10)
        meta = read_init_meta(d)
        assert meta["format"] == fmt and meta["method"] == method and meta["step"] == 10
        assert meta["backend"] == "chatterbox"


# ---- final / warm start --------------------------------------------------------------------------------------------

def _fake_base(d):
    d.mkdir(parents=True)
    for name in ("t3_cfg.safetensors", "s3gen.safetensors", "ve.safetensors", "tokenizer.json"):
        (d / name).write_bytes(b"base-" + name.encode())
    return d


def test_write_final_layout(run_dir, tmp_path, monkeypatch):
    from safetensors.torch import load_file

    rd, cfg = _cfg(run_dir, method={"type": "lora"})
    base = _fake_base(tmp_path / "snap")
    monkeypatch.setattr(tr, "base_dir", lambda: base)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    order = []
    real_mark = tr.mark_complete
    monkeypatch.setattr(tr, "mark_complete", lambda d: (order.append(sorted(p.name for p in d.iterdir())),
                                                        real_mark(d)))
    state = {"text_emb.weight": torch.ones(3, 2), "tfmr.layers.0.q.weight": torch.zeros(2, 2)}
    final = tr.write_final(rd, cfg, state, 20, adapter)
    assert final == rd.checkpoints_dir / "final"
    sd = load_file(str(final / "t3_cfg.safetensors"))
    assert set(sd) == set(state) and not any(k.startswith("t3.") for k in sd)
    for name in tr.MODEL_FILES:
        assert (final / name).read_bytes() == (base / name).read_bytes()
    assert not (final / "conds.pt").exists()
    meta = read_init_meta(final)
    assert meta["format"] == "chatterbox-t3" and meta["step"] == 20 and meta["method"] == "lora"
    assert (final / "adapter" / "adapter_config.json").is_file()
    assert (final / ".complete").exists()
    assert ".complete" not in order[0] and "init_meta.json" in order[0] and "t3_cfg.safetensors" in order[0]
    # full: no adapter dir; a re-write replaces the old one
    rd_full, cfg_full = rd, cfg.model_copy(update={"method": {"type": "full"}})
    tr.write_final(rd_full, cfg_full, state, 30, None)
    assert not (final / "adapter").exists() and read_init_meta(final)["step"] == 30


def test_write_final_rejects_prefixed_keys(run_dir, tmp_path, monkeypatch):
    rd, cfg = _cfg(run_dir)
    monkeypatch.setattr(tr, "base_dir", lambda: _fake_base(tmp_path / "snap"))
    with pytest.raises(ValueError, match="t3."):
        tr.write_final(rd, cfg, {"t3.text_emb.weight": torch.ones(1)}, 1, None)


def _init(cfg, fmt):
    return cfg.model_copy(update={"init_from": InitRef(path="x", source_run="r0", checkpoint="final",
                                                       method="lora", format=fmt)})


def test_init_from_final_of_lora_run_loads_plain_t3(run_dir):
    from app.core.backend_kit import write_init_meta

    rd, cfg = _cfg(run_dir)
    rd.init_dir.mkdir(parents=True, exist_ok=True)
    write_init_meta(rd.init_dir, backend="chatterbox", base_model=MODEL, method="lora", format="chatterbox-t3",
                    step=5)
    (rd.init_dir / "t3_cfg.safetensors").write_bytes(b"")
    assert tr.start_weights(rd, _init(cfg, "chatterbox-t3")) == rd.init_dir / "t3_cfg.safetensors"
    write_init_meta(rd.init_dir, backend="chatterbox", base_model=MODEL, method="lora",
                    format="chatterbox-lora-adapter", step=5)
    with pytest.raises(ValueError, match="LoRA adapter"):
        tr.start_weights(rd, _init(cfg, "chatterbox-lora-adapter"))


class _KitT3(nn.Module):
    def __init__(self, hp):
        super().__init__()
        self.hp = hp
        self.text_emb = nn.Embedding(3, 2)
        self.head = nn.Linear(2, 2)


def _fake_kit():
    return types.SimpleNamespace(T3=_KitT3, T3Config=types.SimpleNamespace(english_only=lambda: "en"))


def test_init_from_full_step_checkpoint_strips_wrapper_prefix(run_dir, monkeypatch):
    """A full run's checkpoint-N/ (the Trainer's save of T3Loss: model.safetensors, keys `t3.`) as the init dir."""
    from safetensors.torch import save_file

    from app.core.backend_kit import write_init_meta

    rd, cfg = _cfg(run_dir)
    rd.init_dir.mkdir(parents=True, exist_ok=True)
    write_init_meta(rd.init_dir, backend="chatterbox", base_model=MODEL, method="full", format="chatterbox-t3",
                    step=10)
    ref = _KitT3("en")
    with torch.no_grad():
        for p in ref.parameters():
            p.uniform_()
    save_file({f"t3.{k}": v.contiguous() for k, v in ref.state_dict().items()}, str(rd.init_dir / "model.safetensors"))
    (rd.init_dir / "optimizer.pt").write_bytes(b"")
    path = tr.start_weights(rd, _init(cfg, "chatterbox-t3"))
    assert path == rd.init_dir / "model.safetensors"
    monkeypatch.setattr(tr, "import_kit", _fake_kit)
    t3 = tr.load_t3(path)
    for k, v in ref.state_dict().items():
        assert torch.equal(t3.state_dict()[k], v)


def test_load_t3_plain_keys_strict(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    monkeypatch.setattr(tr, "import_kit", _fake_kit)
    sd = {k: v.contiguous() for k, v in _KitT3("en").state_dict().items()}
    save_file(sd, str(tmp_path / "t3_cfg.safetensors"))
    assert set(tr.load_t3(tmp_path / "t3_cfg.safetensors").state_dict()) == set(sd)
    save_file({**sd, "extra.weight": torch.ones(1)}, str(tmp_path / "bad.safetensors"))
    with pytest.raises(RuntimeError, match="extra.weight"):
        tr.load_t3(tmp_path / "bad.safetensors")


def test_init_dir_without_weights_names_the_dir(run_dir):
    from app.core.backend_kit import write_init_meta

    rd, cfg = _cfg(run_dir)
    rd.init_dir.mkdir(parents=True, exist_ok=True)
    write_init_meta(rd.init_dir, backend="chatterbox", base_model=MODEL, method="full", format="chatterbox-t3",
                    step=10)
    with pytest.raises(FileNotFoundError) as e:
        tr.start_weights(rd, _init(cfg, "chatterbox-t3"))
    assert str(rd.init_dir) in str(e.value)
    assert "t3_cfg.safetensors" in str(e.value) and "model.safetensors" in str(e.value)


def test_start_weights_base_without_init(run_dir, tmp_path, monkeypatch):
    rd, cfg = _cfg(run_dir)
    monkeypatch.setattr(tr, "base_dir", lambda: tmp_path)
    assert tr.start_weights(rd, cfg) == tmp_path / "t3_cfg.safetensors"


def test_learning_rate_required_before_any_model_load(run_dir, monkeypatch):
    from app.core.backend_kit import main
    from app.core.contract import Phase, read_status

    rd, cfg = _cfg(run_dir, {"max_steps": 20})
    loaded = []
    monkeypatch.setattr(tr, "load_t3", lambda p: loaded.append(p))
    monkeypatch.setattr(tr, "start_weights", lambda rd, cfg: loaded.append("start"))
    with pytest.raises(ValueError, match="learning_rate is required"):
        tr.train_chatterbox(rd, cfg, None)
    assert loaded == []
    # through the backend main loop: exit 1, the message in the run status
    with pytest.raises(SystemExit) as e:
        main({Phase.train: tr.train_chatterbox}, ["train", "--run-dir", str(rd.path)])
    assert e.value.code == 1 and loaded == []
    assert "hparams.learning_rate is required (suggested: 1e-5 for full, 1e-4 for lora)" in read_status(rd).message


class _Done(Exception):
    pass


def test_lora_wrapper_built_before_resume(run_dir, tmp_path, monkeypatch):
    rd, cfg = _cfg(run_dir, {"max_steps": 20, "save_steps": 10, "learning_rate": 1e-4}, resume=True,
                   method={"type": "lora"})
    prep = tmp_path / "prep"
    _write_split(prep / "train")
    _write_split(prep / "val", 1)
    _refs(rd, prep, 3)
    ck = rd.checkpoints_dir / "checkpoint-10"
    ck.mkdir(parents=True)
    (ck / ".complete").write_text("")

    calls = []

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.hp = types.SimpleNamespace()
            self.tfmr = nn.Linear(2, 2)
            self.tfmr.config = types.SimpleNamespace()

    class FakeTrainer:
        def __init__(self, model, args, train_dataset, eval_dataset, data_collator, callbacks):
            calls.append("trainer")
            self.args = args

        def train(self, resume_from_checkpoint=None):
            calls.append(("train", resume_from_checkpoint))
            raise _Done

    monkeypatch.setattr(tr, "train_device", lambda: "cpu")
    monkeypatch.setattr(tr, "start_weights", lambda rd, cfg: tmp_path / "t3_cfg.safetensors")
    monkeypatch.setattr(tr, "load_t3", lambda p: Tiny())
    monkeypatch.setattr(tr, "apply_lora", lambda t3, s: (calls.append("apply_lora"), t3)[1])
    monkeypatch.setattr(tr, "import_kit", lambda: types.SimpleNamespace(T3Cond=_cond))
    monkeypatch.setattr(tr, "hf_trainer", lambda: (FakeTrainer, lambda **kw: types.SimpleNamespace(**kw)))
    with pytest.raises(_Done):
        tr.train_chatterbox(rd, cfg, None)
    assert calls == ["apply_lora", "trainer", ("train", str(ck))]


# ---- heavy (GPU VM only) -------------------------------------------------------------------------------------------

@pytest.mark.heavy
def test_train_20_steps_full_and_lora(run_dir, tmp_path):
    """GPU VM only. Clips are 4.5 s so every item has speech targets past the 3 s prompt. Full: 20 steps, then a
    warm start from its checkpoint-10 (model.safetensors, `t3.` keys). LoRA: 10 steps, then a resume to 20."""
    import math
    import shutil

    from app.core.backend_kit import Reporter, latest_checkpoint
    from app.core.contract import InitRef, RunDir, read_metrics, write_config

    from mlops_backend import chatterbox as fam

    def finite_val_loss(rd):
        metrics, _ = read_metrics(rd)
        val = [m.value for m in metrics if m.split == "val" and m.name == "loss"]
        assert val and all(math.isfinite(v) for v in val), val

    for method in ("full", "lora"):
        hp = {"max_steps": 20 if method == "full" else 10, "save_steps": 10 if method == "full" else 5,
              "batch_size": 2, "grad_accum": 1, "learning_rate": 1e-5 if method == "full" else 1e-4}
        rd = run_dir("tts", MODEL, hp, method={"type": method}, texts=["আমি যাব"] * 4, seconds=4.5)
        shutil.rmtree(rd.checkpoints_dir, ignore_errors=True)
        rd.metrics_path.unlink(missing_ok=True)
        cfg = read_config(rd)
        rep = Reporter(rd)
        assert fam.prepare(rd, cfg, rep) == 0
        assert fam.train(rd, cfg, rep) == 0
        if method == "lora":
            assert latest_checkpoint(rd).name == "checkpoint-10"
            assert read_init_meta(rd.checkpoints_dir / "checkpoint-10")["format"] == "chatterbox-lora-adapter"
            cfg2 = cfg.model_copy(update={"resume": True, "hparams": {**hp, "max_steps": 20}})
            assert fam.train(rd, cfg2, rep) == 0  # continues from checkpoint-10, not from scratch
            assert (rd.checkpoints_dir / "checkpoint-20" / ".complete").exists()
        final = rd.checkpoints_dir / "final"
        assert (final / ".complete").exists() and read_init_meta(final)["format"] == "chatterbox-t3"
        assert read_init_meta(final)["step"] == 20
        assert (final / "adapter").is_dir() == (method == "lora")
        finite_val_loss(rd)

        if method == "full":  # warm start from the full run's step checkpoint
            rd2 = RunDir(tmp_path / "warm")
            rd2.ensure()
            rd2.init_dir.mkdir(parents=True, exist_ok=True)
            src = rd.checkpoints_dir / "checkpoint-10"
            for f in ("model.safetensors", "init_meta.json"):
                shutil.copy2(src / f, rd2.init_dir / f)
            cfg3 = cfg.model_copy(update={
                "run_id": "r2", "resume": False, "hparams": {**hp, "max_steps": 5, "save_steps": 5},
                "init_from": InitRef(path=str(rd2.init_dir), source_run="r1", checkpoint="checkpoint-10",
                                     method="full", format="chatterbox-t3")})
            write_config(rd2, cfg3)
            shutil.copy2(rd.prepared_refs_path, rd2.prepared_refs_path)
            assert fam.train(rd2, cfg3, Reporter(rd2)) == 0
            assert (rd2.checkpoints_dir / "final" / ".complete").exists()


def test_resume_rng_state_loads(tmp_path):
    """transformers 4.46 reloads checkpoint-N/rng_state.pth with a bare torch.load; torch >= 2.6 defaults to
    weights_only=True, which rejects the numpy RNG state the Trainer saved (VM failure 2026-12-01)."""
    torch = pytest.importorskip("torch")
    import pickle
    import random as pyrandom

    import numpy as np

    from mlops_backend.train import rng_safe_globals

    f = tmp_path / "rng_state.pth"
    torch.save({"python": pyrandom.getstate(), "numpy": np.random.get_state(), "cpu": torch.random.get_rng_state()}, f)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(f)
    with rng_safe_globals():
        state = torch.load(f)
    assert state["numpy"][0] == "MT19937"


# ---- loss parts logging ---------------------------------------------------------------------------------------------

class _Rep:
    def __init__(self):
        self.rows = []

    def metric(self, step, split, name, value):
        self.rows.append((step, split, name, round(value, 4)))


def test_loss_parts_logged_per_split():
    """speech and text CE are logged apart (train at each log, val at each evaluate): the sum hides which one moves."""
    b = _batch()
    tm, sm = _masks(b)
    bad_t = _logits(b["text_tokens"], b["text_token_lens"], tm, wrong={(0, 0)})
    good_s = _logits(b["speech_tokens"], b["speech_token_lens"], sm)
    model = tr.T3Loss(FakeT3(bad_t, good_s), cond_cls=_cond)
    rep = _Rep()
    cb = tr.loss_parts_callback(model, rep)
    state = types.SimpleNamespace(global_step=7)
    total = float(model(**b)[0]) + float(model(**b)[0])  # two micro-batches in train mode
    cb.on_log(None, state, None, logs={"loss": total / 2})
    rows = {(s, n): v for _, s, n, v in rep.rows}
    assert rows[("train", "speech_loss")] < 1e-4
    assert rows[("train", "text_loss")] == pytest.approx(total / 2, rel=1e-3)
    model.eval()
    model(**b)
    cb.on_evaluate(None, state, None)
    rows = {(s, n): v for _, s, n, v in rep.rows}
    assert rows[("val", "text_loss")] == pytest.approx(total / 2, rel=1e-3) and ("val", "speech_loss") in rows
    # buffers reset: a log with no forward since writes nothing new
    n = len(rep.rows)
    cb.on_log(None, state, None, logs={"loss": 1.0})
    cb.on_evaluate(None, state, None)
    assert len(rep.rows) == n
