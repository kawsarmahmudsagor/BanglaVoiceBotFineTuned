"""Chatterbox converter (light: fake probe / loader / extractor, no model download)."""
import json

import numpy as np
import pytest

from app.core.prepare import PrepareError

from mlops_backend.prepare.chatterbox import (
    DEFAULT_MAX_TEXT_TOKENS, build_chatterbox, chatterbox_spec,
)
from mlops_backend.text import chatterbox_text

VOCAB = frozenset("আমিযাব")
KEYS = {"speech_tokens", "speaker_emb", "prompt_tokens", "text_tokens"}


def row(sid="s", text="আমি যাব", path="/x/a.wav", speaker="a", dur=4.0):
    return {"sample_id": sid, "audio_path": path, "text": text, "speaker": speaker, "duration_s": dur}


def loader(path, sr):
    return np.zeros(sr * 2, dtype="float32")


def fake_extractor(n_text=5):
    def extract(audio, text):
        import torch

        return {"speech_tokens": torch.arange(4), "speaker_emb": torch.zeros(256),
                "prompt_tokens": torch.arange(3), "text_tokens": torch.arange(n_text)}

    return extract


def build(vocab=VOCAB, cap=254, probe=lambda p: 4.0, extractor=None, rep=None):
    return build_chatterbox(vocab, cap, rep=rep, probe=probe, loader=loader,
                            extractor=extractor or fake_extractor())


def test_writes_pt_index_and_refs(tiny_tts_ds, tmp_path):
    torch = pytest.importorskip("torch")
    import soundfile as sf

    _, rows = tiny_tts_ds(n=4)
    for r in rows:
        r["text"] = "আমি যাব"
    out = tmp_path / "out"
    res = build()({"train": rows[:3], "val": rows[3:]}, out)
    assert res.counts == {"train": 3, "val": 1} and not res.skipped
    for r in rows[:3]:
        d = torch.load(out / "train" / f"{r['sample_id']}.pt")
        assert set(d) == KEYS
    index = json.loads((out / "train" / "index.json").read_text(encoding="utf-8"))
    assert [e["sample_id"] for e in index] == ["t0", "t1", "t2"]
    assert index[0] == {"sample_id": "t0", "speaker": "a", "text": chatterbox_text("আমি যাব"), "duration": 4.0}
    assert (out / "val" / "t3.pt").is_file()
    for spk in ("a", "b"):
        assert sf.info(str(out / "refs" / f"{spk}.wav")).samplerate == 24000
        assert (out / "refs" / f"{spk}.txt").read_text(encoding="utf-8") == chatterbox_text("আমি যাব")


def test_duration_bounds_skip(tmp_path):
    pytest.importorskip("torch")
    probe = lambda p: {"/x/short.wav": 0.5, "/x/long.wav": 41.0}.get(p, 4.0)  # noqa: E731
    res = build(probe=probe)({"train": [row("ok"), row("s", path="/x/short.wav"), row("l", path="/x/long.wav")]},
                             tmp_path)
    assert res.counts["train"] == 1
    assert [s.reason for s in res.skipped] == ["duration 0.5 s < 1.0 s", "duration 41.0 s > 40 s"]


def test_clip_within_prompt_skipped(tmp_path):
    pytest.importorskip("torch")
    probe = lambda p: {"/x/p3.wav": 3.0, "/x/p2.wav": 2.5, "/x/p31.wav": 3.1}.get(p, 4.0)  # noqa: E731
    res = build(probe=probe)({"train": [row("ok"), row("a", path="/x/p3.wav"), row("b", path="/x/p2.wav"),
                                        row("c", path="/x/p31.wav")]}, tmp_path)
    assert res.counts["train"] == 2
    assert [(s.sample_id, s.reason) for s in res.skipped] == [
        ("a", "duration 3.0 s <= 3.0 s prompt: no speech target"),
        ("b", "duration 2.5 s <= 3.0 s prompt: no speech target")]


def test_oov_text_skipped(tmp_path):
    pytest.importorskip("torch")
    res = build()({"train": [row("ok"), row("bad", text="আমি xy")]}, tmp_path)
    assert [(s.sample_id, s.reason) for s in res.skipped] == [
        ("bad", "characters not in the Chatterbox vocab: x, y")]


def test_long_text_kept_when_cap_raised(tmp_path):
    pytest.importorskip("torch")
    out = tmp_path / "o"
    res = build(cap=600, extractor=fake_extractor(350))({"train": [row("a")]}, out)
    assert res.counts["train"] == 1 and (out / "train" / "a.pt").is_file()


def test_long_text_reason(tmp_path):
    pytest.importorskip("torch")
    calls = []

    def ext(audio, text):
        calls.append(text)
        return fake_extractor(350 if len(calls) == 1 else 5)(audio, text)

    res = build(extractor=ext)({"train": [row("long"), row("short")]}, tmp_path)
    assert [(s.sample_id, s.reason) for s in res.skipped] == [
        ("long", "text is 350 tokens > max_text_tokens 254")]
    assert res.counts["train"] == 1


def test_empty_text_and_undecodable_audio_skipped(tmp_path):
    pytest.importorskip("torch")

    def probe(p):
        if p == "/x/bad.wav":
            raise ValueError("boom")
        return 4.0

    res = build(probe=probe)({"train": [row("ok"), row("e", text="  "), row("b", path="/x/bad.wav")]}, tmp_path)
    assert [(s.sample_id, s.reason) for s in res.skipped] == [
        ("e", "empty text"), ("b", "undecodable audio: ValueError")]


def test_extractor_failure_skips_row(tmp_path):
    pytest.importorskip("torch")
    good = fake_extractor()

    def ext(audio, text):
        if text == chatterbox_text("আমি আমি"):
            raise IndexError("empty")
        return good(audio, text)

    res = build(extractor=ext)({"train": [row("ok"), row("x", text="আমি আমি")]}, tmp_path)
    assert [(s.sample_id, s.reason) for s in res.skipped] == [("x", "feature extraction failed: IndexError")]


def test_empty_split_raises(tmp_path):
    with pytest.raises(PrepareError):
        build()({"train": [row(text="  ")]}, tmp_path)


def test_short_reference_warns(tmp_path, capsys):
    pytest.importorskip("torch")
    build(probe=lambda p: 4.0)({"train": [row("a1"), row("a2", speaker="b")]}, tmp_path)
    err = capsys.readouterr().err
    assert "reference clip for speaker a is 4.0 s (< 5 s)" in err
    assert "reference clip for speaker b is 4.0 s (< 5 s)" in err


def test_long_reference_does_not_warn(tmp_path, capsys):
    pytest.importorskip("torch")
    build(probe=lambda p: 6.0)({"train": [row("a1", dur=6.0)]}, tmp_path)
    assert "reference clip" not in capsys.readouterr().err


def test_spec_params():
    spec = chatterbox_spec(DEFAULT_MAX_TEXT_TOKENS)
    assert spec.family == "chatterbox" and spec.version == 1
    from app.core.text import BN_NORMALIZE_VERSION
    from mlops_backend.code import BASE_REPO, BASE_REVISION, CODE_REVISION
    from mlops_backend.text import TEXT_FN_VERSION

    assert spec.params == {
        "base_model": BASE_REPO, "base_revision": BASE_REVISION, "code_revision": CODE_REVISION,
        "bn_normalize_version": BN_NORMALIZE_VERSION, "text_fn_version": TEXT_FN_VERSION,
        "sample_rate": 16000, "max_seconds": 40, "prompt_seconds": 3.0, "max_text_tokens": 1024,
    }
    assert chatterbox_spec(600).params["max_text_tokens"] == 600


def _patch_family(monkeypatch, tmp_path):
    import mlops_backend.chatterbox as fam

    tok = tmp_path / "snap"
    tok.mkdir(exist_ok=True)
    (tok / "tokenizer.json").write_text(json.dumps({"model": {"vocab": {c: i for i, c in enumerate("আমিযাব")}}}),
                                        encoding="utf-8")
    monkeypatch.setattr(fam, "base_dir", lambda: tok)
    import mlops_backend.prepare.chatterbox as prep

    monkeypatch.setattr(prep, "make_extractor", lambda d: fake_extractor())
    monkeypatch.setattr(prep, "probe_duration", lambda p: 4.0)  # the fixture clips are 0.5 s
    return fam


def test_prepare_chatterbox_writes_prepared_refs(run_dir, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from app.core.contract import read_config, read_prepared_refs

    fam = _patch_family(monkeypatch, tmp_path)
    rd = run_dir("tts", "BosonLab/chatterbox-bangla", texts=["আমি যাব"] * 4)
    cfg = read_config(rd)
    assert fam.prepare_chatterbox(rd, cfg, None) == 0
    assert fam.prepare is fam.prepare_chatterbox
    refs = read_prepared_refs(rd)
    assert [r["role"] for r in refs] == ["train", "eval"]
    assert refs[0]["spec"]["params"]["max_text_tokens"] == 1024 and refs[0]["counts"]["train"] == 2
    # second run: cache hit, same prepared dir
    assert fam.prepare_chatterbox(rd, cfg, None) == 0
    assert read_prepared_refs(rd)[0]["path"] == refs[0]["path"]


def test_prepare_chatterbox_max_text_tokens_from_hparams(run_dir, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    from app.core.contract import read_config, read_prepared_refs

    fam = _patch_family(monkeypatch, tmp_path)
    rd = run_dir("tts", "BosonLab/chatterbox-bangla", {"prepare": {"max_text_tokens": 600}}, texts=["আমি যাব"] * 4)
    assert fam.prepare_chatterbox(rd, read_config(rd), None) == 0
    assert read_prepared_refs(rd)[0]["spec"]["params"]["max_text_tokens"] == 600


def test_max_seconds_from_hparams(run_dir, monkeypatch, tmp_path):
    """hparams.prepare.max_seconds raises the clip cap (default 40 s) and is part of the prep spec."""
    pytest.importorskip("torch")
    from app.core.contract import read_config, read_prepared_refs

    fam = _patch_family(monkeypatch, tmp_path)
    rd = run_dir("tts", "BosonLab/chatterbox-bangla", {"prepare": {"max_seconds": 55}}, texts=["আমি যাব"] * 4)
    assert fam.prepare_chatterbox(rd, read_config(rd), None) == 0
    assert read_prepared_refs(rd)[0]["spec"]["params"]["max_seconds"] == 55


def test_long_clip_kept_under_raised_cap(tmp_path):
    pytest.importorskip("torch")
    probe = lambda p: 50.0 if p == "/x/long.wav" else 4.0  # noqa: E731
    rows = {"train": [row("ok"), row("x", path="/x/long.wav")]}
    assert build(probe=probe)(rows, tmp_path / "a").skipped[0].reason == "duration 50.0 s > 40 s"
    from mlops_backend.prepare.chatterbox import build_chatterbox

    res = build_chatterbox(VOCAB, 254, probe=probe, extractor=fake_extractor(), loader=loader, max_seconds=55)(rows, tmp_path / "b")
    assert res.counts["train"] == 2 and not res.skipped
