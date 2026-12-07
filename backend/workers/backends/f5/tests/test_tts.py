"""F5 train / eval / export (light: no torch / f5_tts / network, except the heavy-marked ones)."""
import json
import math
import sys

import pytest

from app.core.backend_kit import NanGuard, StopFlag, TrainingDiverged, latest_checkpoint, read_init_meta
from app.core.contract import Phase, read_config, read_metrics

from mlops_backend.tts import (
    TEXT_EMBED_KEY, TrainFinished, TrainStopped, UpdateHook, ema_export_state, pick_state_dict, pick_weights_file,
    plan_expansion, prune_checkpoints, publish_checkpoint, slim_state, split_sentences, keep_count, save_interval, strip_to_model_keys, total_updates, update_dir,
    updates_per_epoch, check_load_result, pick_ref,
)

MODEL = "ai4bharat/IndicF5"


# ---- key mapping ------------------------------------------------------------------------------------------------

def test_strip_wrapper_prefix_and_drop_bookkeeping():
    sd = {"ema_model.transformer.text_embed.text_embed.weight": 1, "ema_model.transformer.proj_out.bias": 2,
          "ema_model.initted": 3, "ema_model.step": 4, "vocoder.x": 5}
    assert strip_to_model_keys(sd) == {TEXT_EMBED_KEY: 1, "transformer.proj_out.bias": 2}


def test_strip_prefers_ema_copy_when_both_present():
    sd = {"model.transformer.text_embed.text_embed.weight": "online",
          "ema_model.transformer.text_embed.text_embed.weight": "ema"}
    assert strip_to_model_keys(sd) == {TEXT_EMBED_KEY: "ema"}


def test_strip_no_prefix_is_identity():
    sd = {TEXT_EMBED_KEY: 1, "transformer.x": 2}
    assert strip_to_model_keys(sd) == sd


def test_strip_unrecognized_layout_fails_loudly():
    with pytest.raises(ValueError, match="text_embed"):
        strip_to_model_keys({"foo.bar": 1})


def test_pick_state_dict_variants():
    assert pick_state_dict({"ema_model_state_dict": {"a": 1}, "model_state_dict": {"a": 2}}) == {"a": 1}
    assert pick_state_dict({"ema_model_state_dict": {"a": 1}, "model_state_dict": {"a": 2}}, ema=False) == {"a": 2}
    assert pick_state_dict({"model_state_dict": {"a": 2}}) == {"a": 2}
    assert pick_state_dict({"a": 3}) == {"a": 3}


def test_ema_export_state_strips_ema_prefix():
    ck = {"ema_model_state_dict": {"ema_model.transformer.text_embed.text_embed.weight": 1, "initted": 0, "step": 5},
          "model_state_dict": {}, "update": 7}
    assert ema_export_state(ck) == {TEXT_EMBED_KEY: 1}


def test_pick_weights_file():
    assert pick_weights_file(["config.json", "model.safetensors", "vocab.txt"]) == "model.safetensors"
    assert pick_weights_file(["a/model.safetensors", "model.safetensors"]) == "model.safetensors"
    assert pick_weights_file(["README.md", "checkpoints/model_1250000.pt", "vocab.txt"]) == "checkpoints/model_1250000.pt"
    assert pick_weights_file(["x.json", "sub/deep/w.safetensors"]) == "sub/deep/w.safetensors"
    with pytest.raises(FileNotFoundError, match="weights"):
        pick_weights_file(["config.json", "vocab.txt"])


def test_plan_expansion():
    assert plan_expansion(rows=11, vocab_size=10) == 0  # rows = vocab + 1 (index 0 is the filler)
    assert plan_expansion(rows=11, vocab_size=15) == 5
    with pytest.raises(ValueError, match="smaller"):
        plan_expansion(rows=11, vocab_size=8)


def test_check_load_result_ignores_mel_buffers_only():
    check_load_result(["mel_spec.mel_stft.mel_scale.fb"], ["mel_spec.mel_stft.spectrogram.window"])
    with pytest.raises(RuntimeError, match="transformer.a") as e:
        check_load_result(["transformer.a"], ["wrapper.b"])
    assert "wrapper.b" in str(e.value)


@pytest.mark.heavy
def test_embedding_expansion_shape():
    import torch

    from mlops_backend.tts import expand_rows

    w = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    out = expand_rows(w, 2)
    assert out.shape == (6, 3) and torch.equal(out[:4], w)
    assert torch.allclose(out[4], w.mean(0)) and torch.allclose(out[5], w.mean(0))
    assert expand_rows(w, 0).shape == (4, 3)


# ---- update dirs / checkpoint contract ---------------------------------------------------------------------------

def _cfg(run_dir, **hp):
    rd = run_dir("tts", MODEL, hp)
    return rd, read_config(rd)


def test_update_dir_naming_and_latest(run_dir, tmp_path):
    rd, cfg = _cfg(run_dir)
    src = tmp_path / "model_last.pt"
    src.write_bytes(b"w")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("a\nb\n", encoding="utf-8")
    assert update_dir(rd, 40).name == "update-40"
    for n in (9, 100, 40):
        src.write_bytes(b"w")
        publish_checkpoint(src, update_dir(rd, n), cfg, n, vocab)
    (rd.checkpoints_dir / "update-500").mkdir()  # no .complete: not a checkpoint
    assert latest_checkpoint(rd) == update_dir(rd, 100)


def test_publish_checkpoint_meta_before_complete_and_contents(run_dir, tmp_path):
    rd, cfg = _cfg(run_dir)
    src = tmp_path / "model_last.pt"
    src.write_bytes(b"weights")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("a\n", encoding="utf-8")
    d = update_dir(rd, 3)
    seen = []
    orig = __import__("mlops_backend.tts", fromlist=["mark_complete"]).mark_complete

    def spy(p):
        seen.append((p / "init_meta.json").is_file())
        orig(p)

    import mlops_backend.tts as t

    t.mark_complete = spy
    try:
        publish_checkpoint(src, d, cfg, 3, vocab)
    finally:
        t.mark_complete = orig
    assert seen == [True]
    assert (d / "model_last.pt").read_bytes() == b"weights" and (d / "vocab.txt").read_text(encoding="utf-8") == "a\n"
    meta = read_init_meta(d)
    assert meta["format"] == "f5-pt" and meta["backend"] == "f5" and meta["method"] == "full" and meta["step"] == 3
    assert (d / ".complete").exists() and not list(d.glob("*.tmp"))


def test_publish_checkpoint_resave_overwrites(run_dir, tmp_path):
    rd, cfg = _cfg(run_dir)
    src = tmp_path / "m.pt"
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("a\n", encoding="utf-8")
    d = update_dir(rd, 1)
    src.write_bytes(b"1")
    publish_checkpoint(src, d, cfg, 1, vocab)
    src.write_bytes(b"22")
    publish_checkpoint(src, d, cfg, 1, vocab)
    assert (d / "model_last.pt").read_bytes() == b"22" and (d / ".complete").exists()


def test_publish_moves_source_file(run_dir, tmp_path):
    rd, cfg = _cfg(run_dir)
    src = tmp_path / "model_last.pt"
    src.write_bytes(b"w")
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("a\n", encoding="utf-8")
    publish_checkpoint(src, update_dir(rd, 1), cfg, 1, vocab)
    assert not src.exists() and (update_dir(rd, 1) / "model_last.pt").read_bytes() == b"w"


def _mk(rd, n, complete=True):
    d = update_dir(rd, n)
    d.mkdir(parents=True)
    (d / "model_last.pt").write_bytes(b"x")
    if complete:
        (d / ".complete").write_text("")


def test_prune_keeps_latest_k_complete_and_final(run_dir):
    rd, _ = _cfg(run_dir)
    for n in (10, 20, 30, 40):
        _mk(rd, n)
    _mk(rd, 15, complete=False)  # incomplete, older than newest complete: removable
    _mk(rd, 50, complete=False)  # newer than the newest complete: in progress, kept
    (rd.checkpoints_dir / "final").mkdir()
    prune_checkpoints(rd, 2)
    left = sorted(d.name for d in rd.checkpoints_dir.iterdir())
    assert left == ["final", "update-30", "update-40", "update-50"]


def test_prune_never_deletes_newest_even_with_k_zero(run_dir):
    rd, _ = _cfg(run_dir)
    for n in (1, 2):
        _mk(rd, n)
    prune_checkpoints(rd, 0)
    assert [d.name for d in rd.checkpoints_dir.iterdir()] == ["update-2"]


def test_keep_count_default_and_override(run_dir):
    _, cfg = _cfg(run_dir)
    assert keep_count(cfg.hparams) == 2
    assert keep_count({"keep_checkpoints": 5}) == 5
    assert keep_count({"keep_checkpoints": 0}) == 1


def test_pick_state_dict_accepts_ema_only_and_slim_state():
    slim = {"ema_model_state_dict": {"ema_model.transformer.text_embed.text_embed.weight": 1}}
    assert pick_state_dict(slim) == slim["ema_model_state_dict"]
    assert pick_state_dict(slim, ema=False) == slim["ema_model_state_dict"]
    full = {"ema_model_state_dict": {"e": 1}, "model_state_dict": {"m": 2}, "optimizer_state_dict": {}, "update": 3}
    assert slim_state(full) == {"ema_model_state_dict": {"e": 1}}


def test_capabilities_has_keep_checkpoints():
    caps = json.loads((__import__("pathlib").Path(__file__).parent.parent / "capabilities.json").read_text("utf-8"))
    hp = caps["tasks"]["tts"]["schema"]["properties"]["hparams"]["properties"]
    assert hp["keep_checkpoints"]["minimum"] == 1


def test_split_sentences_keeps_danda():
    assert split_sentences("আমি যাব। তুমি এসো। শেষ") == ["আমি যাব।", "তুমি এসো।", "শেষ"]
    assert split_sentences("  এক।  ") == ["এক।"]
    assert split_sentences("") == []
    assert split_sentences("।।") == ["।", "।"]


# ---- schedule helpers --------------------------------------------------------------------------------------------

def test_updates_per_epoch_and_total():
    # 100 clips x 2.56 s = 256 s -> 256*24000/256 = 24000 frames; batch 3200 frames -> 8 batches; accum 2 -> 4 updates
    assert updates_per_epoch([2.56] * 100, 3200, 2) == 4
    assert updates_per_epoch([], 3200, 1) == 1
    assert total_updates({"epochs": 3}, 4) == 12
    assert total_updates({"epochs": 2.5}, 4) == 10
    assert total_updates({"epochs": 3, "max_steps": 20}, 4) == 20
    assert total_updates({}, 4) == 4


def test_count_batches_matches_f5_dynamic_batch_sampler():
    """Partly filled batches: total frames / batch_frames undercounts (r-758b08c2: 192 estimated, 207 real)."""
    import random

    from torch.utils.data import SequentialSampler

    from f5_tts.model.dataset import DynamicBatchSampler
    from mlops_backend.tts import HOP, SAMPLE_RATE, count_batches, quiet_progress_bars

    quiet_progress_bars()

    class Durations:
        def __init__(self, d):
            self.d = d

        def __len__(self):
            return len(self.d)

        def get_frame_len(self, i):
            return self.d[i] * SAMPLE_RATE / HOP

    rng = random.Random(0)
    for _ in range(50):
        d = [rng.uniform(0.3, 30) for _ in range(rng.randint(0, 300))]
        bf, ms = rng.choice([800, 3200, 9600]), rng.choice([0, 4, 32])
        real = len(DynamicBatchSampler(SequentialSampler(Durations(d)), bf, max_samples=ms))
        assert count_batches(d, bf, ms) == real, (len(d), bf, ms)
    # 3 clips of 0.6 x batch_frames: one per batch (3 batches), though the frames fit in 2
    clip = 0.6 * 3200 * HOP / SAMPLE_RATE
    assert count_batches([clip] * 3, 3200) == 3
    assert count_batches([clip * 2], 3200) == 0  # longer than a batch: dropped, as F5 does


def test_save_interval():
    assert save_interval({"save_steps": 7}, 1000) == 7
    assert save_interval({}, 1000) == 100
    assert save_interval({}, 100) == 50


# ---- per-update hook ---------------------------------------------------------------------------------------------

def _hook(run_dir, total=10, saved=None):
    from app.core.backend_kit import Reporter

    rd = run_dir("tts", MODEL)
    stop = StopFlag()
    saved = [] if saved is None else saved
    return rd, stop, saved, UpdateHook(Reporter(rd), stop, NanGuard(), total, saved.append)


def test_hook_logs_metrics_and_dedupes_repeated_step(run_dir):
    rd, stop, saved, hook = _hook(run_dir)
    hook({"loss": 0.5, "lr": 1e-5}, step=1)
    hook({"loss": 0.5, "lr": 1e-5}, step=1)  # accumulation micro-batch repeats the step
    hook({"loss": 0.4, "lr": 1e-5}, step=2)
    ms = [(m.step, m.name, m.value) for m in read_metrics(rd)[0]]
    assert ms.count((1, "loss", 0.5)) == 1 and (2, "loss", 0.4) in ms and (1, "lr", 1e-5) in ms
    assert saved == []


def test_hook_nan_guard_after_three(run_dir):
    _, _, _, hook = _hook(run_dir)
    hook({"loss": math.nan}, step=1)
    hook({"loss": math.nan}, step=2)
    with pytest.raises(TrainingDiverged, match="lower learning_rate"):
        hook({"loss": math.nan}, step=3)


def test_hook_stop_saves_then_stops(run_dir):
    _, stop, saved, hook = _hook(run_dir)
    hook({"loss": 1.0}, step=1)
    stop.requested = True
    with pytest.raises(TrainStopped):
        hook({"loss": 1.0}, step=2)
    assert saved == [2]


def test_hook_finishes_at_total(run_dir):
    _, _, saved, hook = _hook(run_dir, total=3)
    hook({"loss": 1.0}, step=2)
    with pytest.raises(TrainFinished):
        hook({"loss": 1.0}, step=3)
    assert saved == [3]


def test_hook_stop_at_natural_end_counts_as_finished(run_dir):
    _, stop, saved, hook = _hook(run_dir, total=3)
    stop.requested = True
    with pytest.raises(TrainFinished):
        hook({"loss": 1.0}, step=3)


def test_hook_status_is_train_phase(run_dir):
    from app.core.contract import read_status

    rd, _, _, hook = _hook(run_dir, total=10)
    hook({"loss": 1.0}, step=4)
    st = read_status(rd)
    assert st.phase == Phase.train and st.step == 4 and st.total_steps == 10


def test_step_line_formats_known_values():
    from mlops_backend.tts import step_line

    assert step_line(12, 100, 0.81234, 2e-5, 0.0521, 6.123) == \
        "{'step': 12/100, 'loss': '0.8123', 'learning_rate': '2.000e-05', 'epoch': '0.052', 'updates_per_s': '6.12'}"
    assert step_line(1, 5, None, None, None) == "{'step': 1/5}"


def test_hook_prints_one_line_per_update_with_epoch_and_rate(run_dir, capsys):
    from app.core.backend_kit import Reporter

    rd = run_dir("tts", MODEL)
    ticks = iter([100.0, 102.0])
    hook = UpdateHook(Reporter(rd), StopFlag(), NanGuard(), 10, [].append, per_epoch=4, clock=lambda: next(ticks))
    hook({"loss": 0.5, "lr": 1e-5}, step=1)
    hook({"loss": 0.5, "lr": 1e-5}, step=1)  # repeated micro-batch: no second line
    hook({"loss": 0.4, "lr": 2e-5}, step=3)
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "{'step': 1/10, 'loss': '0.5', 'learning_rate': '1.000e-05', 'epoch': '0.250'}",
        "{'step': 3/10, 'loss': '0.4', 'learning_rate': '2.000e-05', 'epoch': '0.750', 'updates_per_s': '1.00'}",
    ]


# ---- reference choice + dispatch ---------------------------------------------------------------------------------

def test_pick_ref_speaker_then_default_then_first(tmp_path):
    for n in ("default", "a", "b c"):
        (tmp_path / f"{n.replace(' ', '_')}.wav").write_bytes(b"")
        (tmp_path / f"{n.replace(' ', '_')}.txt").write_text("t", encoding="utf-8")
    assert pick_ref(tmp_path, "a").name == "a.wav"
    assert pick_ref(tmp_path, "b c").name == "b_c.wav"
    assert pick_ref(tmp_path, "zzz").name == "default.wav"
    (tmp_path / "default.wav").unlink()
    assert pick_ref(tmp_path, None).name == "a.wav"
    for f in tmp_path.glob("*.wav"):
        f.unlink()
    with pytest.raises(FileNotFoundError):
        pick_ref(tmp_path, "a")


def test_family_module_exposes_phases():
    from mlops_backend import f5

    assert callable(f5.prepare) and callable(f5.train) and callable(f5.eval) and callable(f5.export)


def test_eval_requires_complete_final(run_dir):
    from mlops_backend.tts import eval_f5

    rd, cfg = _cfg(run_dir)
    (rd.checkpoints_dir / "final").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="no completed final checkpoint"):
        eval_f5(rd, cfg, None)


def test_export_requires_complete_final_and_names_format(run_dir):
    from mlops_backend.tts import f5_exporters

    rd, cfg = _cfg(run_dir)
    ex = f5_exporters(rd, cfg)
    assert set(ex) == {"f5-ckpt"}
    with pytest.raises(RuntimeError, match="no completed final checkpoint"):
        ex["f5-ckpt"](rd.export_dir / "f5-ckpt")


def test_baseline_key_has_max_samples_and_init(run_dir):
    from app.core.contract import InitRef
    from mlops_backend.tts import f5_baseline_key

    rd = run_dir("tts", MODEL)
    cfg = read_config(rd)
    assert f5_baseline_key(cfg, 5)["max_samples"] == 5
    cfg2 = cfg.model_copy(update={"init_from": InitRef(path="/x", source_run="r0", checkpoint="final", method="full", format="f5-pt")})
    assert f5_baseline_key(cfg2, 5) != f5_baseline_key(cfg, 5)
    assert f5_baseline_key(cfg, 5)["tail_pad_s"] == 0.6


# ---- sentence endings ----------------------------------------------------------------------------------------------

def test_default_duration_matches_upstream_formula():
    from mlops_backend.tts import default_duration_s

    # 10 s reference at 24 kHz = 937 frames; ref text 100 bytes (ends in "." -> " " appended = 101 bytes)
    ref_text = "a" * 99 + "."
    gen = "b" * 50
    expect = (937 + int(937 / 101 * 50)) * 256 / 24000
    assert default_duration_s(240000, 24000, ref_text, gen) == pytest.approx(expect)
    # a 16 kHz reference is measured after resampling to 24 kHz
    assert default_duration_s(160000, 16000, ref_text, gen) == pytest.approx(expect)
    # Bangla: bytes, not characters; a multi-byte last char gets no extra space
    assert default_duration_s(240000, 24000, "আমি।", "তুমি") == pytest.approx(
        (937 + int(937 / 12 * 12)) * 256 / 24000)
    # under 10 bytes upstream slows to speed 0.3
    assert default_duration_s(240000, 24000, ref_text, "ab") == pytest.approx(
        (937 + int(937 / 101 * 2 / 0.3)) * 256 / 24000)


def _tone_then_silence(speech_s: float, silence_s: float, sr: int = 24000):
    import numpy as np

    t = np.arange(int(speech_s * sr)) / sr
    return np.concatenate([0.5 * np.sin(2 * np.pi * 220 * t), np.zeros(int(silence_s * sr))]).astype(np.float32)


def test_trim_tail_keeps_fixed_silence_after_speech():
    from mlops_backend.tts import trim_tail

    out = trim_tail(_tone_then_silence(1.0, 1.0))
    assert len(out) / 24000 == pytest.approx(1.25, abs=0.021)


def test_trim_tail_leaves_short_tails_and_silence_alone():
    import numpy as np
    from mlops_backend.tts import trim_tail

    w = _tone_then_silence(1.0, 0.1)
    assert len(trim_tail(w)) == len(w)
    z = np.zeros(24000, dtype=np.float32)
    assert len(trim_tail(z)) == len(z)
    assert len(trim_tail(np.zeros(10, dtype=np.float32))) == 10


def test_join_sentences_puts_gap_between_only():
    import numpy as np
    from mlops_backend.tts import join_sentences

    a, b = np.ones(100, dtype=np.float32), np.ones(50, dtype=np.float32)
    out = join_sentences([a, b], sr=1000, gap_s=0.2)
    assert len(out) == 350 and out[100:300].max() == 0 and out[-1] == 1
    assert len(join_sentences([a], sr=1000)) == 100
    assert len(join_sentences([])) == 0


def _fake_infer(monkeypatch, calls, wave):
    import types

    mod = types.ModuleType("f5_tts.infer.utils_infer")

    def infer_process(ref_audio, ref_text, text, model, vocoder, **kw):
        calls.append(kw)
        return wave, 24000, None

    mod.infer_process = infer_process
    monkeypatch.setitem(sys.modules, "f5_tts.infer.utils_infer", mod)


def test_synth_sentence_pads_duration_and_trims(monkeypatch, tmp_path):
    import soundfile as sf
    from mlops_backend.tts import default_duration_s, synth_sentence

    ref = tmp_path / "ref.wav"
    sf.write(ref, _tone_then_silence(2.0, 0.0), 24000)
    calls: list = []
    _fake_infer(monkeypatch, calls, _tone_then_silence(1.0, 1.0))
    out = synth_sentence("m", "v", str(ref), "আমি যাব। ", "তুমি এসো।", "cpu", nfe_step=16)
    want = default_duration_s(48000, 24000, "আমি যাব। ", "তুমি এসো।") + 0.6
    assert calls[0]["fix_duration"] == pytest.approx(want)
    assert calls[0]["nfe_step"] == 16 and calls[0]["mel_spec_type"] == "vocos"
    assert len(out) / 24000 == pytest.approx(1.25, abs=0.021)


def test_synth_sentence_speed_and_keep(monkeypatch, tmp_path):
    import soundfile as sf
    from mlops_backend.tts import TAIL_PAD_S, default_duration_s, synth_sentence

    ref = tmp_path / "ref.wav"
    sf.write(ref, _tone_then_silence(2.0, 0.0), 24000)
    calls: list = []
    _fake_infer(monkeypatch, calls, _tone_then_silence(1.0, 1.0))
    out = synth_sentence("m", "v", str(ref), "আমি যাব। ", "তুমি এসো।", "cpu", speed=0.8, keep_s=0.05)
    want = default_duration_s(48000, 24000, "আমি যাব। ", "তুমি এসো।", speed=0.8) + TAIL_PAD_S
    assert calls[0]["fix_duration"] == pytest.approx(want)
    assert want > default_duration_s(48000, 24000, "আমি যাব। ", "তুমি এসো।") + TAIL_PAD_S
    assert len(out) / 24000 == pytest.approx(1.05, abs=0.021)


def test_synth_sentence_without_pad_is_upstream(monkeypatch, tmp_path):
    from mlops_backend.tts import synth_sentence

    calls: list = []
    wave = _tone_then_silence(1.0, 1.0)
    _fake_infer(monkeypatch, calls, wave)
    out = synth_sentence("m", "v", str(tmp_path / "unused.wav"), "x", "y", "cpu", tail_pad_s=0)
    assert calls[0]["fix_duration"] is None and len(out) == len(wave)


# ---- heavy (GPU VM only) -----------------------------------------------------------------------------------------

@pytest.mark.heavy
def test_f5_20_updates_and_synthesize(run_dir, monkeypatch, tmp_path):
    from app.core.backend_kit import Reporter
    from app.core.contract import read_eval_results
    from mlops_backend import f5 as p

    rd = run_dir("tts", MODEL, {"max_steps": 20, "batch_size_frames": 3200, "grad_accum": 1, "learning_rate": 1e-5,
                                "warmup_steps": 2, "save_steps": 10, "eval": {"max_samples": 2}},
                 export=["f5-ckpt"])
    cfg = read_config(rd)
    rep = Reporter(rd)
    assert p.prepare(rd, cfg, rep) == 0
    assert p.train(rd, cfg, rep) == 0
    final = rd.checkpoints_dir / "final"
    assert (final / ".complete").exists() and (final / "model_last.pt").is_file() and (final / "vocab.txt").is_file()
    assert read_init_meta(final)["format"] == "f5-pt"
    assert (update_dir(rd, 10) / ".complete").exists() and (update_dir(rd, 20) / ".complete").exists()
    assert p.eval(rd, cfg, rep) == 0
    res = read_eval_results(rd).metrics
    assert "rtf" in res
    assert p.export(rd, cfg, rep) == 0
    out = rd.export_dir / "f5-ckpt"
    assert (out / "model.safetensors").is_file() and (out / "vocab.txt").is_file() and (out / "refs").is_dir()
    assert json.loads(rd.export_manifest_path.read_text())["artifacts"][0]["serve_with"] == "f5-tts"


@pytest.mark.heavy
def test_torchaudio_reads_source_formats(tmp_path):
    """F5's CustomDataset loads audio_path with torchaudio: it must open the formats users bring."""
    import subprocess

    import numpy as np
    import torchaudio

    from app.core.backend_kit.audio import write_flac, write_wav

    t = np.arange(24000) / 24000
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    write_wav(tmp_path / "a.wav", audio, 24000)
    write_flac(tmp_path / "a.flac", audio, 24000)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_path / "a.wav"), str(tmp_path / "a.mp3")],
                   check=True)
    for name in ("a.wav", "a.flac", "a.mp3"):
        wav, sr = torchaudio.load(str(tmp_path / name))
        assert wav.shape[0] >= 1 and wav.shape[1] > 20000 and sr == 24000


@pytest.mark.heavy
def test_f5_stop_then_resume_and_retention(run_dir, monkeypatch, tmp_path):
    import torch

    from app.core.backend_kit import Reporter
    from mlops_backend import f5 as p
    import mlops_backend.tts as t

    hp = {"max_steps": 30, "batch_size_frames": 3200, "grad_accum": 1, "learning_rate": 1e-5, "warmup_steps": 2,
          "save_steps": 10, "keep_checkpoints": 2}
    rd = run_dir("tts", MODEL, hp)
    cfg = read_config(rd)
    rep = Reporter(rd)
    assert p.prepare(rd, cfg, rep) == 0

    orig = t.UpdateHook.__call__

    def stopping(self, values, step=None, log_kwargs=None):
        if step == 12:
            self.stop.requested = True
        return orig(self, values, step, log_kwargs)

    monkeypatch.setattr(t.UpdateHook, "__call__", stopping)
    assert p.train(rd, cfg, rep) == 143
    assert (update_dir(rd, 12) / ".complete").exists()
    monkeypatch.setattr(t.UpdateHook, "__call__", orig)

    cfg2 = cfg.model_copy(update={"resume": True})
    assert p.train(rd, cfg2, rep) == 0
    final = rd.checkpoints_dir / "final"
    assert read_init_meta(final)["step"] == 30
    assert len(list(rd.checkpoints_dir.glob("update-*"))) <= 2
    ck = torch.load(str(final / "model_last.pt"), map_location="cpu", weights_only=True)
    assert set(ck) == {"ema_model_state_dict"}
    assert not (rd.path / "work" / "f5_ckpt").exists()


def test_hub_downloads_use_the_default_hf_cache(monkeypatch):
    """cache_dir stays None: HF_HOME applies through $HF_HOME/hub, the cache `hf cache scan` sees."""
    import sys
    import types

    from mlops_backend import f5 as p
    import mlops_backend.tts as t

    calls = []
    hub = types.ModuleType("huggingface_hub")
    hub.list_repo_files = lambda repo: ["model.safetensors", "vocab.txt"]
    hub.hf_hub_download = lambda repo, name, **kw: (calls.append(kw), name)[1]
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setenv("HF_HOME", "/data/models/hf")
    monkeypatch.setattr(t, "pick_weights_file", lambda files: "model.safetensors")
    monkeypatch.setattr(t, "pick_vocab_file", lambda files: "vocab.txt")
    t.hub_files("x/y")
    monkeypatch.setattr(p, "read_vocab", lambda path: ["a"])
    p.hub_vocab("x/y")
    assert calls and all(kw.get("cache_dir") is None for kw in calls)


def test_model_cfg_matches_upstream_legacy_f5tts_base():
    """IndicF5 is a pre-v1 F5 checkpoint: its arch must equal upstream's F5TTS_Base.yaml. pe_attn_head in particular
    (rotary on head 0 only) changes no weight shape, so a mismatch loads cleanly and then synthesizes garble."""
    import importlib.util
    from pathlib import Path

    import yaml

    from mlops_backend.tts import MODEL_CFG

    pkg = Path(importlib.util.find_spec("f5_tts").submodule_search_locations[0])
    arch = yaml.safe_load((pkg / "configs" / "F5TTS_Base.yaml").read_text(encoding="utf-8"))["model"]["arch"]
    arch.pop("attn_backend", None)  # runtime choice, not part of the trained model
    arch.pop("attn_mask_enabled", None)
    arch.pop("checkpoint_activations", None)
    assert {k: MODEL_CFG.get(k) for k in arch} == arch
