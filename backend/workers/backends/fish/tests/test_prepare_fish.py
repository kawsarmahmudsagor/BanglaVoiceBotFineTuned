"""Fish converter (light: fake probe / loader / tool runner, no model download, no fish-speech checkout)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from app.core.prepare import PrepareError

from mlops_backend.prepare.fish import (
    DEFAULT_VQ_BATCH_SIZE, build_fish, fish_spec, run_tools, write_lab_tree,
)
from mlops_backend.text import fish_text

UP = Path("/up")
CODEC = Path("/m/codec.pth")


def row(sid="s", text="আমি যাব", path="/x/a.wav", speaker="a", dur=4.0):
    return {"sample_id": sid, "audio_path": path, "text": text, "speaker": speaker, "duration_s": dur}


def loader(path, sr):
    return np.zeros(sr * 2, dtype="float32")


class FakeRunner:
    """Records calls; extract_vq writes a .npy next to every audio file (except `no_npy` stems); build_dataset
    writes one protos file. `fail` = tool name ('extract_vq' / 'build_dataset') that exits 3."""

    def __init__(self, no_npy=(), fail=None):
        self.calls = []
        self.no_npy = set(no_npy)
        self.fail = fail

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        tool = Path(argv[1]).stem
        rc = 3 if tool == self.fail else 0
        if rc == 0 and tool == "extract_vq":
            for f in Path(argv[2]).rglob("*"):
                if f.suffix in (".wav", ".flac") and f.stem not in self.no_npy:
                    np.save(f.with_suffix(".npy"), np.zeros((10, 5), dtype="int64"))
        if rc == 0 and tool == "build_dataset":
            out = Path(argv[argv.index("--output") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / "00000000.protos").write_bytes(b"x")

        class R:
            returncode = rc

        return R()


def make_src(tmp_path, n=3, ext=".wav"):
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    rows = []
    for i in range(n):
        p = src / f"c{i}{ext}"
        p.write_bytes(b"RIFF")
        rows.append(row(f"t{i}", path=str(p), speaker="ab"[i % 2]))
    return rows


def lab_tree(rows, out, probe=lambda p: 4.0, **kw):
    return write_lab_tree(rows, out, probe, min_seconds=kw.pop("min_seconds", 0.5),
                          max_seconds=kw.pop("max_seconds", 30), **kw)


def test_lab_tree_layout(tmp_path):
    rows = make_src(tmp_path)
    rows[0]["text"] = "  আমি   ২ টা  "
    out = tmp_path / "out" / "train"
    kept, skipped = lab_tree(rows, out)
    assert not skipped and [k["sample_id"] for k in kept] == ["t0", "t1", "t2"]
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "audio/a/t0.lab", "audio/a/t0.wav", "audio/a/t2.lab", "audio/a/t2.wav", "audio/b/t1.lab", "audio/b/t1.wav"]
    assert (out / "audio" / "a" / "t0.lab").read_text(encoding="utf-8") == fish_text("  আমি   ২ টা  ")
    assert (out / "audio" / "a" / "t0.wav").read_bytes() == b"RIFF"
    assert kept[0]["text"] == fish_text(rows[0]["text"]) and kept[0]["duration_s"] == 4.0
    assert kept[0]["audio_path"] == str(Path(rows[0]["audio_path"]).resolve())


def test_lab_tree_safe_speaker_and_link_fallback(tmp_path):
    rows = make_src(tmp_path, n=1)
    rows[0]["speaker"] = "a b/c"
    calls = []

    def link(src, dst):
        calls.append((src, dst))
        Path(dst).write_bytes(Path(src).read_bytes())

    kept, _ = lab_tree(rows, tmp_path / "o", link=link)
    assert (tmp_path / "o" / "audio" / "a_b_c" / "t0.wav").is_file()
    assert calls and kept[0]["speaker"] == "a b/c"


def test_lab_tree_hard_link_falls_back_to_copy(tmp_path, monkeypatch):
    import os

    rows = make_src(tmp_path, n=1)

    def no_link(*a):
        raise OSError("cross-device")

    monkeypatch.setattr(os, "link", no_link)
    lab_tree(rows, tmp_path / "o")
    assert (tmp_path / "o" / "audio" / "a" / "t0.wav").read_bytes() == b"RIFF"


def test_lab_tree_skips(tmp_path):
    rows = make_src(tmp_path, n=5)
    rows[3]["text"] = "   "
    durs = {rows[1]["audio_path"]: 0.3, rows[2]["audio_path"]: 31.0}

    def probe(p):
        if p == rows[4]["audio_path"]:
            raise ValueError("boom")
        return durs.get(p, 4.0)

    kept, skipped = lab_tree(rows, tmp_path / "o", probe=probe)
    assert [k["sample_id"] for k in kept] == ["t0"]
    assert [(s.sample_id, s.split, s.reason) for s in skipped] == [
        ("t1", "o", "duration 0.3 s < 0.5 s"), ("t2", "o", "duration 31.0 s > 30 s"),
        ("t3", "o", "empty text"), ("t4", "o", "undecodable audio: ValueError")]


def test_lab_tree_unsupported_audio_format_skipped(tmp_path):
    rows = make_src(tmp_path, n=1, ext=".opus")
    kept, skipped = lab_tree(rows, tmp_path / "o")
    assert not kept and skipped[0].reason == "audio format .opus is not read by extract_vq"


def test_run_tools_argv_cwd_and_batch_size(tmp_path):
    rows = make_src(tmp_path)
    split = tmp_path / "o" / "train"
    kept, _ = lab_tree(rows, split)
    runner = FakeRunner()
    kept2, skipped = run_tools(split, kept, python="py", upstream=UP, codec=CODEC, vq_batch_size=DEFAULT_VQ_BATCH_SIZE,
                               runner=runner)
    assert DEFAULT_VQ_BATCH_SIZE == 4
    assert len(kept2) == 3 and not skipped
    (a1, k1), (a2, k2) = runner.calls
    assert a1 == ["py", "tools/vqgan/extract_vq.py", str(split / "audio"), "--num-workers", "1", "--batch-size", "4",
                  "--config-name", "modded_dac_vq", "--checkpoint-path", str(CODEC)]
    assert a2 == ["py", "tools/llama/build_dataset.py", "--input", str(split / "audio"), "--output",
                  str(split / "protos"), "--text-extension", ".lab", "--num-workers", "16"]
    for kw in (k1, k2):
        assert kw["cwd"] == str(UP)
        assert kw["env"]["PYTHONPATH"].split(__import__("os").pathsep)[0] == str(UP)
    assert (split / "protos" / "00000000.protos").is_file()


def test_run_tools_vq_batch_size_passed(tmp_path):
    split = tmp_path / "o" / "train"
    kept, _ = lab_tree(make_src(tmp_path), split)
    runner = FakeRunner()
    run_tools(split, kept, python="py", upstream=UP, codec=CODEC, vq_batch_size=2, runner=runner)
    argv = runner.calls[0][0]
    assert argv[argv.index("--batch-size") + 1] == "2"


@pytest.mark.parametrize("tool", ["extract_vq", "build_dataset"])
def test_run_tools_failure_raises(tmp_path, tool):
    split = tmp_path / "o" / "train"
    kept, _ = lab_tree(make_src(tmp_path), split)
    with pytest.raises(PrepareError, match=rf"{tool} failed \(exit 3\); see logs/stderr.log"):
        run_tools(split, kept, python="py", upstream=UP, codec=CODEC, vq_batch_size=4, runner=FakeRunner(fail=tool))


def test_run_tools_missing_npy_skips_and_removes(tmp_path):
    split = tmp_path / "o" / "train"
    kept, _ = lab_tree(make_src(tmp_path), split)
    kept2, skipped = run_tools(split, kept, python="py", upstream=UP, codec=CODEC, vq_batch_size=4,
                               runner=FakeRunner(no_npy={"t1"}))
    assert [k["sample_id"] for k in kept2] == ["t0", "t2"]
    assert [(s.sample_id, s.split, s.reason) for s in skipped] == [
        ("t1", "train", "no VQ tokens (extract_vq skipped the file)")]
    assert not (split / "audio" / "b" / "t1.wav").exists() and not (split / "audio" / "b" / "t1.lab").exists()


def test_run_tools_no_protos_raises(tmp_path):
    split = tmp_path / "o" / "train"
    kept, _ = lab_tree(make_src(tmp_path), split)

    def runner(argv, **kw):
        if "extract_vq" in argv[1]:
            for f in Path(argv[2]).rglob("*.wav"):
                np.save(f.with_suffix(".npy"), np.zeros((10, 5), dtype="int64"))

        class R:
            returncode = 0

        return R()

    with pytest.raises(PrepareError, match="no .protos"):
        run_tools(split, kept, python="py", upstream=UP, codec=CODEC, vq_batch_size=4, runner=runner)


def build(runner=None, probe=lambda p: 4.0, **kw):
    return build_fish(CODEC, upstream=UP, python="py", probe=probe, loader=loader, runner=runner or FakeRunner(), **kw)


def test_build_splits_counts_files_and_refs(tmp_path):
    import soundfile as sf

    rows = make_src(tmp_path, n=4)
    out = tmp_path / "out"
    res = build()({"train": rows[:3], "val": rows[3:]}, out)
    assert res.counts == {"train": 3, "val": 1} and not res.skipped
    assert res.files == ["train/protos/00000000.protos", "val/protos/00000000.protos"]
    for spk in ("a", "b"):
        assert sf.info(str(out / "refs" / f"{spk}.wav")).samplerate == 44100
        assert (out / "refs" / f"{spk}.txt").read_text(encoding="utf-8") == fish_text("আমি যাব")


def test_build_empty_split_raises(tmp_path):
    rows = make_src(tmp_path, n=2)
    for r in rows:
        r["text"] = " "
    with pytest.raises(PrepareError, match="split train is empty"):
        build()({"train": rows}, tmp_path / "out")


def test_build_all_npy_missing_raises(tmp_path):
    rows = make_src(tmp_path, n=2)
    with pytest.raises(PrepareError, match="split train is empty"):
        build(runner=FakeRunner(no_npy={"t0", "t1"}))({"train": rows}, tmp_path / "out")


def test_short_reference_warns(tmp_path, capsys):
    build()({"train": make_src(tmp_path, n=2)}, tmp_path / "out")
    assert "reference clip for speaker a is 4.0 s (< 5 s)" in capsys.readouterr().err


def test_spec_params():
    from app.core.contract import RunConfig
    from app.core.text import BN_NORMALIZE_VERSION
    from mlops_backend.code import BASE_REPO, BASE_REVISION, CODE_REVISION
    from mlops_backend.text import TEXT_FN_VERSION

    def cfg(hp):
        return RunConfig(run_id="r", attempt=1, resume=False, task="tts", backend="fish", base_model=BASE_REPO,
                         method={"type": "lora"}, hparams=hp, export=[], seed=1, datasets={}, prepared_root="p")

    spec = fish_spec(cfg({}))
    assert spec.family == "fish" and spec.version == 1
    assert spec.params == {
        "base_model": BASE_REPO, "base_revision": BASE_REVISION, "code_revision": CODE_REVISION,
        "bn_normalize_version": BN_NORMALIZE_VERSION, "text_fn_version": TEXT_FN_VERSION,
        "min_seconds": 0.5, "max_seconds": 30, "codec_config": "modded_dac_vq"}
    other = fish_spec(cfg({"prepare": {"max_seconds": 20, "min_seconds": 1, "vq_batch_size": 2}}))
    assert (other.params["max_seconds"], other.params["min_seconds"]) == (20, 1)
    assert fish_spec(cfg({"prepare": {"vq_batch_size": 2}})).hash() == spec.hash()  # batch size is not in the key


def _patch_family(monkeypatch, tmp_path):
    import mlops_backend.fish as fam
    import mlops_backend.prepare.fish as prep

    snap = tmp_path / "snap"
    snap.mkdir(exist_ok=True)
    (snap / "codec.pth").write_bytes(b"c")
    up = tmp_path / "up"
    (up / "fish_speech").mkdir(parents=True, exist_ok=True)
    runner = FakeRunner()
    monkeypatch.setattr(fam, "base_dir", lambda: snap)
    monkeypatch.setattr(fam, "upstream_dir", lambda: up)
    monkeypatch.setattr(prep, "run_command", runner)
    monkeypatch.setattr(prep, "probe_duration", lambda p: 4.0)  # the fixture clips are 0.5 s
    return fam, runner, snap, up


def test_prepare_fish_end_to_end(run_dir, monkeypatch, tmp_path):
    from app.core.contract import read_config, read_prepared_refs

    fam, runner, snap, up = _patch_family(monkeypatch, tmp_path)
    rd = run_dir("tts", "fishaudio/s2-pro", texts=["আমি যাব"] * 4)
    cfg = read_config(rd)
    assert fam.prepare_fish(rd, cfg, None) == 0
    assert fam.prepare is fam.prepare_fish
    refs = read_prepared_refs(rd)
    assert [r["role"] for r in refs] == ["train", "eval"]
    assert refs[0]["counts"] == {"train": 2, "val": 1, "test": 1}
    assert refs[0]["spec"]["family"] == "fish"
    root = Path(refs[0]["path"])
    assert (root / "train" / "protos" / "00000000.protos").is_file()
    assert (root / "refs" / "spk.wav").is_file()
    argv, kw = runner.calls[0]
    assert argv[0] == sys.executable and kw["cwd"] == str(up)
    assert argv[argv.index("--checkpoint-path") + 1] == str(snap / "codec.pth")
    n = len(runner.calls)
    assert fam.prepare_fish(rd, cfg, None) == 0  # cache hit: no tool runs
    assert len(runner.calls) == n
    assert read_prepared_refs(rd)[0]["path"] == refs[0]["path"]


def test_prepare_fish_cache_without_protos_fails(run_dir, monkeypatch, tmp_path):
    from app.core.contract import read_config, read_prepared_refs

    fam, *_ = _patch_family(monkeypatch, tmp_path)
    rd = run_dir("tts", "fishaudio/s2-pro", texts=["আমি যাব"] * 4)
    cfg = read_config(rd)
    assert fam.prepare_fish(rd, cfg, None) == 0
    root = Path(read_prepared_refs(rd)[0]["path"])
    (root / "val" / "protos" / "00000000.protos").unlink()
    with pytest.raises(RuntimeError, match="missing .*protos"):
        fam.prepare_fish(rd, cfg, None)
