import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from voicebot.bn.ct2 import ensure_ct2
from voicebot.bn.runs import load_entries, scan_runs
from voicebot.catalog import by_slug, load_catalog
from voicebot.config import REPO_ROOT, Settings
from voicebot.models import ModelError, ModelManager

CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"


def make_run(root: Path, rid: str, task: str, fmt: str | None, *, backend="x", base="b/m", train="ds1", metrics=None,
             refs=False, mtime=None, art_dir=True) -> Path:
    run = root / rid
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(
        {"task": task, "backend": backend, "base_model": base, "datasets": {"train": {"name": train}}}))
    if fmt:
        export = run / "export" / "out"
        (run / "export").mkdir()
        if art_dir:
            export.mkdir()
            if refs:
                (export / "refs").mkdir()
        (run / "export" / "manifest.json").write_text(json.dumps({"artifacts": [{"path": "out", "format": fmt}]}))
    if metrics:
        (run / "eval").mkdir()
        (run / "eval" / "results.json").write_text(json.dumps({"metrics": metrics}))
    if mtime is not None:
        os.utime(run, (mtime, mtime))
    return run


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-5af3e11f", "asr", "ct2", backend="whisper", metrics={"wer": 0.144}, mtime=1000)
    make_run(root, "r-f5f5f5f5", "tts", "f5-ckpt", backend="f5", metrics={"cer": 0.05}, refs=True, mtime=2000)
    make_run(root, "r-cb000001", "tts", "chatterbox-dir", backend="chatterbox", mtime=3000)
    make_run(root, "r-c0500001", "tts", "cosyvoice-dir", backend="cosyvoice", mtime=4000)
    return root


def test_scan_finds_each_export_type(runs):
    entries = scan_runs(runs)
    assert sorted(e.slug for e in entries) == ["r-5af3e11f", "r-c0500001", "r-cb000001", "r-f5f5f5f5"]
    e = by_slug(entries)
    stt = e["r-5af3e11f"]
    assert (stt.kind, stt.role, stt.engine, stt.device, stt.language) == ("stt", "final", "faster_whisper", "cuda", "bn")
    assert stt.options == {"compute_type": "float16"} and stt.model == str(runs / "r-5af3e11f" / "export" / "out")
    assert {s: (e[s].kind, e[s].engine, e[s].family) for s in ("r-f5f5f5f5", "r-cb000001", "r-c0500001")} == {
        "r-f5f5f5f5": ("tts", "worker", "f5"), "r-cb000001": ("tts", "worker", "chatterbox"),
        "r-c0500001": ("tts", "worker", "cosyvoice")}
    f5 = e["r-f5f5f5f5"]
    assert f5.options == {"dataset": "ds1", "run": "r-f5f5f5f5",
                          "refs_dir": str(runs / "r-f5f5f5f5" / "export" / "out" / "refs")}
    assert "refs_dir" not in e["r-cb000001"].options and f5.model == str(runs / "r-f5f5f5f5" / "export" / "out")


def test_scan_skips_unfinished_and_unsupported_runs(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-00000001", "asr", None)                                   # no manifest
    make_run(root, "r-00000002", "asr", "nemo")                                 # unsupported ASR export
    make_run(root, "r-00000003", "asr", "safetensors")                          # qwen export
    make_run(root, "r-00000004", "tts", "ct2")                                  # export of the wrong task
    make_run(root, "r-00000005", "tts", "f5-ckpt", art_dir=False)               # artifact missing on disk
    make_run(root, "r-00000006", "llm", "f5-ckpt")                              # not a speech task
    (root / "r-00000007").mkdir()                                               # empty dir
    (root / "r-00000008").mkdir(); (root / "r-00000008" / "config.json").write_text("{bad")
    (root / "r-00000009").write_text("a file, not a run")
    assert scan_runs(root) == []
    assert scan_runs(tmp_path / "missing") == []


def test_label_carries_eval_metric(runs):
    e = by_slug(scan_runs(runs))
    assert "WER 14.4%" in e["r-5af3e11f"].label and "r-5af3e11f" in e["r-5af3e11f"].label
    assert "CER 5.0%" in e["r-f5f5f5f5"].label and "ds1" in e["r-f5f5f5f5"].label
    assert "eval" not in e["r-cb000001"].label


def test_base_catalog_loads_ten_bangla_entries():
    entries = load_catalog(CATALOG)
    assert [e.slug for e in entries] == ["whisper-turbo-bn", "fish-transcribe-2-pro-free", "indicf5", "chatterbox-bangla", "cosyvoice3-bengali",
                                         "cosyvoice3-base", "fish-s3-pro-free", "qwen3-5-9b", "gemma-4-e4b",
                                         "bangla-llm-qwen2-5-7b", "fish-s2-pro"]
    e = by_slug(entries)
    stt = e["whisper-turbo-bn"]
    assert (stt.model, stt.engine, stt.device, stt.language, stt.options) == (
        "mozilla-ai/whisper-large-v3-turbo-bn", "faster_whisper", "cuda", "bn", {"compute_type": "float16"})
    assert {s: (e[s].engine, e[s].family, e[s].model) for s in list(e)[2:6]} == {
        "indicf5": ("worker", "f5", "ai4bharat/IndicF5"),
        "chatterbox-bangla": ("worker", "chatterbox", "BosonLab/chatterbox-bangla"),
        "cosyvoice3-bengali": ("worker", "cosyvoice", "kawshikbuet17/bengali-cosyvoice3-tts"),
        "cosyvoice3-base": ("worker", "cosyvoice", "FunAudioLLM/Fun-CosyVoice3-0.5B-2512")}


def test_entries_base_first_runs_newest_first(runs, tmp_path):
    slugs = [e.slug for e in load_entries(CATALOG, runs)]
    base = [e.slug for e in load_entries(CATALOG, tmp_path / "no-runs")]  # 10 where the Bangla-LLM GGUF exists (VM)
    assert base[:9] == ["whisper-turbo-bn", "fish-transcribe-2-pro-free", "indicf5", "chatterbox-bangla",
                        "cosyvoice3-bengali", "cosyvoice3-base", "fish-s3-pro-free", "qwen3-5-9b", "gemma-4-e4b"]
    assert slugs[:len(base)] == base
    assert slugs[len(base):] == ["r-c0500001", "r-cb000001", "r-f5f5f5f5", "r-5af3e11f"]


def test_entries_drop_a_run_that_reuses_a_base_slug(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-00000001", "asr", "ct2")
    cat = tmp_path / "c.toml"
    cat.write_text('[[entry]]\nslug="r-00000001"\nkind="stt"\nrole="final"\nengine="e"\nmodel="m"\ndevice="cpu"\nfamily="f"\n')
    entries = load_entries(cat, root)
    assert [(e.slug, e.model) for e in entries] == [("r-00000001", "m")]


def test_rescan_keeps_current_models(runs, tmp_path):
    base = load_catalog(CATALOG)
    m = ModelManager(base + scan_runs(runs)[:1], Settings.load(env={"STT_FINAL": "whisper-turbo-bn", "TTS_MODEL": "indicf5"}),
                     recorder_factory=lambda f, r, **k: object(), tts_factory=lambda e: object(), unload=lambda o: None)
    m.start(False, {})
    m.rescan(load_entries(CATALOG, runs))
    assert m.current == {"stt_final": "whisper-turbo-bn", "stt_realtime": "off", "tts": "indicf5"}
    assert m.entry("stt_final").slug == "whisper-turbo-bn" and m.entry("tts").slug == "indicf5"
    assert {"r-c0500001", "r-5af3e11f"} <= set(m.entries)            # new runs are selectable
    assert m.validate("tts", "r-c0500001").family == "cosyvoice"
    m.rescan([e for e in base if e.slug != "indicf5"])                # the model in use outlives its catalog entry
    assert m.entry("tts").slug == "indicf5" and "r-c0500001" not in m.entries


def test_startup_falls_back_to_base_entries(runs):
    from voicebot.web import FALLBACK

    entries = load_entries(CATALOG, runs)
    s = Settings.load(env={"STT_FINAL": "r-gone", "TTS_MODEL": "r-gone"})
    m = ModelManager(entries, s, recorder_factory=lambda f, r, **k: f.slug, tts_factory=lambda e: e.slug)
    with pytest.raises(ModelError, match="r-gone"):
        m.start(False, {})
    m.settings = replace(s, **FALLBACK)
    assert m.start(False, {}) == ("whisper-turbo-bn", "indicf5")


class FakeConverter:
    calls: list = []

    def __init__(self, model, copy_files):
        self.model, self.copy_files = model, copy_files

    def convert(self, out, quantization, force):
        FakeConverter.calls.append((self.model, self.copy_files, quantization, force))
        Path(out).mkdir(parents=True)
        (Path(out) / "model.bin").write_bytes(b"x")
        (Path(out) / "tokenizer.json").write_text("{}")


@pytest.fixture(autouse=True)
def _reset_calls():
    FakeConverter.calls = []


def test_ensure_ct2_passes_ct2_dir_through(tmp_path):
    d = tmp_path / "ct2"; d.mkdir(); (d / "model.bin").write_bytes(b"x")
    assert ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter) == str(d)
    assert ensure_ct2("small.en", tmp_path / "cache", converter=FakeConverter) == "small.en"   # faster-whisper's own names
    assert FakeConverter.calls == [] and not (tmp_path / "cache").exists()


def test_ensure_ct2_converts_once(tmp_path):
    cache = tmp_path / "cache"
    first = ensure_ct2("mozilla-ai/whisper-large-v3-turbo-bn", cache, converter=FakeConverter)
    second = ensure_ct2("mozilla-ai/whisper-large-v3-turbo-bn", cache, converter=FakeConverter)
    assert first == second and Path(first).parent == cache and (Path(first) / "model.bin").exists()
    assert FakeConverter.calls == [("mozilla-ai/whisper-large-v3-turbo-bn", ["preprocessor_config.json"], "float16", True)]
    assert not list(cache.glob("*.part"))


def test_ensure_ct2_converts_a_transformers_dir(tmp_path):
    d = tmp_path / "hf"; d.mkdir(); (d / "config.json").write_text("{}")
    out = ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter)
    assert out != str(d) and (Path(out) / "model.bin").exists() and len(FakeConverter.calls) == 1


def test_ensure_ct2_reconverts_a_retrained_dir_at_the_same_path(tmp_path):
    import os
    d = tmp_path / "hf"; d.mkdir(); (d / "model.safetensors").write_bytes(b"v1")
    first = ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter)
    assert ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter) == first and len(FakeConverter.calls) == 1
    (d / "model.safetensors").write_bytes(b"v2 retrained")
    st = (d / "model.safetensors").stat(); os.utime(d / "model.safetensors", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    second = ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter)
    assert second != first and len(FakeConverter.calls) == 2


def test_ensure_ct2_concurrent_conversions_use_their_own_part_dirs(tmp_path):
    import threading
    parts, both_in, lock = [], threading.Barrier(2, timeout=5), threading.Lock()

    class Slow(FakeConverter):
        def convert(self, out, quantization, force):
            with lock:
                parts.append(out)
            both_in.wait()   # both conversions run at once
            super().convert(out, quantization, force)

    results = []
    ts = [threading.Thread(target=lambda: results.append(ensure_ct2("org/model", tmp_path / "cache", converter=Slow)))
          for _ in range(2)]
    for t in ts: t.start()
    for t in ts: t.join(10)
    assert len(set(parts)) == 2 and len(results) == 2 and results[0] == results[1]
    assert (Path(results[0]) / "model.bin").exists() and not list((tmp_path / "cache").glob("*.part"))


def test_ensure_ct2_source_without_tokenizer_json(tmp_path, monkeypatch):
    """A repo with vocab.json/merges.txt only: the converter is never asked to copy tokenizer.json (it would raise
    before converting) and tokenizer.json is written from the model's tokenizer afterwards."""
    from voicebot.bn import ct2
    d = tmp_path / "hf"; d.mkdir()
    for f in ("config.json", "vocab.json", "merges.txt", "preprocessor_config.json"):
        (d / f).write_text("{}")

    class Strict(FakeConverter):
        def __init__(self, model, copy_files):
            missing = [f for f in copy_files if not (Path(model) / f).exists()]
            if missing:
                raise ValueError(f"File {missing[0]} does not exist in model {model}")
            super().__init__(model, copy_files)

        def convert(self, out, quantization, force):
            FakeConverter.calls.append((self.model, self.copy_files, quantization, force))
            Path(out).mkdir(parents=True)
            (Path(out) / "model.bin").write_bytes(b"x")   # no tokenizer.json, like the real converter here

    saved = []
    monkeypatch.setattr(ct2, "_save_tokenizer", lambda model, path: (saved.append(model), path.write_text("{}")))
    out = ensure_ct2(str(d), tmp_path / "cache", converter=Strict)
    assert saved == [str(d)] and (Path(out) / "tokenizer.json").exists() and (Path(out) / "model.bin").exists()


def test_ensure_ct2_key_ignores_files_that_are_not_the_model(tmp_path):
    d = tmp_path / "hf"; d.mkdir(); (d / "model.safetensors").write_bytes(b"v1"); (d / "config.json").write_text("{}")
    first = ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter)
    (d / "train.log").write_text("step 1")                 # a run dir gains logs and checkpoints
    (d / "logs").mkdir(); (d / "logs" / "events.txt").write_text("x")
    assert ensure_ct2(str(d), tmp_path / "cache", converter=FakeConverter) == first and len(FakeConverter.calls) == 1


# ---- readable run names (name.json, written by the platform) --------------------------------------------------------

def _named(runs, rid, name):
    run = runs / rid
    st = run.stat()
    (run / "name.json").write_text(json.dumps({"run_id": rid, "name": name, "auto_name": name}, ensure_ascii=False),
                                   encoding="utf-8")
    os.utime(run, (st.st_atime, st.st_mtime))


def test_label_uses_run_name(runs):
    _named(runs, "r-f5f5f5f5", "Sonya · IndicF5 · from base · Dec 7")
    _named(runs, "r-5af3e11f", "STT · Whisper turbo · openslr53 · Nov 26")
    e = by_slug(scan_runs(runs))
    assert e["r-f5f5f5f5"].label == "Sonya · IndicF5 · from base · Dec 7, eval CER 5.0% (r-f5f5f5f5)"
    assert e["r-f5f5f5f5"].options["run_name"] == "Sonya · IndicF5 · from base · Dec 7"
    assert e["r-5af3e11f"].label == "STT · Whisper turbo · openslr53 · Nov 26, eval WER 14.4% (r-5af3e11f)"


def test_unnamed_or_corrupt_name_keeps_todays_label(runs):
    before = {e.slug: e.label for e in scan_runs(runs)}
    (runs / "r-f5f5f5f5" / "name.json").write_text("{bad", encoding="utf-8")
    (runs / "r-cb000001" / "name.json").write_text(json.dumps({"name": ""}), encoding="utf-8")
    after = {e.slug: e.label for e in scan_runs(runs)}
    assert after == before
    assert "run_name" not in by_slug(scan_runs(runs))["r-f5f5f5f5"].options


def test_load_entries_skips_a_gguf_llm_entry_whose_file_is_missing(tmp_path):
    there = tmp_path / "here.gguf"
    there.write_bytes(b"x")
    cat = tmp_path / "catalog.toml"
    rows = [("hf-llm", "org/repo-GGUF:Q4_K_M"), ("gone-llm", str(tmp_path / "missing.gguf")), ("file-llm", str(there))]
    cat.write_text("".join(
        f'[[entry]]\nslug = "{s}"\nkind = "llm"\nengine = "llamacpp"\nmodel = "{m.replace(chr(92), "/")}"\n'
        f'device = "cuda"\nfamily = "qwen"\n\n' for s, m in rows), encoding="utf-8")
    assert [e.slug for e in load_entries(cat, tmp_path / "no-runs")] == ["hf-llm", "file-llm"]


# ---- fish-dir runs (platform fish backend: Fish Audio S2 Pro LoRA, merged) ------------------------------------------

def test_scan_lists_fish_dir_runs(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-f1500001", "tts", "fish-dir", backend="fish", base="fishaudio/s2-pro", refs=True,
             metrics={"eval_loss": 2.8})
    (e,) = scan_runs(root)
    export = root / "r-f1500001" / "export" / "out"
    assert (e.kind, e.engine, e.family, e.device, e.model) == ("tts", "fish", "fish", "cuda", str(export))
    assert e.options == {"dataset": "ds1", "run": "r-f1500001", "refs_dir": [str(export / "refs")]}
    assert "r-f1500001" in e.label and "fish-dir" in e.label


def _fish_catalog(tmp_path, model, refs='"/srv/mlops/refs/long"'):
    cat = tmp_path / "c.toml"
    cat.write_text(
        '[[entry]]\nslug = "fish-s2-pro"\nkind = "tts"\nengine = "fish"\n'
        f'model = "{str(model).replace(chr(92), "/")}"\ndevice = "cuda"\nfamily = "fish"\nvram_mb = 20000\n'
        f'options = {{ server_dir = "/srv/fs", port = 8099, compile = true, temperature = 0.7, refs_dir = {refs} }}\n',
        encoding="utf-8")
    return cat


def test_fish_run_inherits_server_options_and_long_refs_without_base_weights(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-f1500001", "tts", "fish-dir", backend="fish", refs=True)
    entries = by_slug(load_entries(_fish_catalog(tmp_path, tmp_path / "no-weights"), root))
    assert "fish-s2-pro" not in entries                       # base weights absent: the base entry is left out
    e = entries["r-f1500001"]
    export = root / "r-f1500001" / "export" / "out"
    assert e.vram_mb == 20000 and e.model == str(export)
    assert {k: e.options.get(k) for k in ("server_dir", "port", "compile")} == {
        "server_dir": "/srv/fs", "port": 8099, "compile": True}
    assert e.options["refs_dir"] == [str(export / "refs"), "/srv/mlops/refs/long"]


def test_fish_run_with_base_weights_and_a_refs_list(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-f1500001", "tts", "fish-dir", backend="fish")
    weights = tmp_path / "s2-pro"; weights.mkdir()
    entries = by_slug(load_entries(_fish_catalog(tmp_path, weights, '["/a", "/b"]'), root))
    assert "fish-s2-pro" in entries
    export = root / "r-f1500001" / "export" / "out"
    assert entries["r-f1500001"].options["refs_dir"] == [str(export / "refs"), "/a", "/b"]


def test_fish_run_without_a_fish_catalog_entry_keeps_its_own_refs(tmp_path):
    root = tmp_path / "runs"
    make_run(root, "r-f1500001", "tts", "fish-dir", backend="fish")
    cat = tmp_path / "c.toml"
    cat.write_text('[[entry]]\nslug="x"\nkind="stt"\nrole="final"\nengine="e"\nmodel="m"\ndevice="cpu"\nfamily="f"\n')
    e = by_slug(load_entries(cat, root))["r-f1500001"]
    assert "server_dir" not in e.options and e.vram_mb == 0
    assert e.options["refs_dir"] == [str(root / "r-f1500001" / "export" / "out" / "refs")]
