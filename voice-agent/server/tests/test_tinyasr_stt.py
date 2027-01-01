"""tinyasr on the CPU (voicebot.bn.tinyasr_stt). The library and models are only used where they are present."""
import gzip
import json

import numpy as np
import pytest

import voicebot.stt  # noqa: F401  (registers the engine, as the server does)
from voicebot.bn import tinyasr_stt
from voicebot.bn.runs import load_entries
from voicebot.catalog import load_catalog
from voicebot.config import REPO_ROOT
from voicebot.stt import entry_kwargs

CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"


@pytest.mark.parametrize("slug, lang", [("tinyasr-bn", "bn"), ("tinyasr-ar", "ar")])
def test_catalog_entry_uses_no_gpu_and_builds_recorder_kwargs(slug, lang):
    e = {x.slug: x for x in load_catalog(CATALOG)}[slug]
    assert (e.kind, e.role, e.device, e.vram_mb, e.language) == ("stt", "final", "cpu", 0, lang)
    kw = entry_kwargs(e)
    assert kw["transcription_engine"] == "tinyasr" and kw["device"] == "cpu"
    assert kw["transcription_engine_options"]["lang"] == lang
    assert kw["transcription_engine_options"]["revision"] == tinyasr_stt.REVISION


def test_words_text_joins_and_collapses_spaces():
    assert tinyasr_stt.words_text([{"text": "আমি"}, {"text": "১"}, {"text": "টা", "join": True}, {"text": "নেব।"}]) \
        == "আমি ১টা নেব।"
    assert tinyasr_stt.words_text([]) == ""


def test_read_file_unpacks_gzip_only(tmp_path):
    (tmp_path / "a").write_bytes(b"TZF7x")
    (tmp_path / "b").write_bytes(gzip.compress(b"TZF7x"))
    assert tinyasr_stt.read_file(tmp_path / "a") == tinyasr_stt.read_file(tmp_path / "b") == b"TZF7x"


def finished_run(root):
    run = root / "r-tiny"
    export = run / "export" / "tzf"
    export.mkdir(parents=True)
    (export / "model.tzf.gz").write_bytes(b"x")
    (run / "config.json").write_text(json.dumps({"task": "asr", "backend": "tinyasr"}), encoding="utf-8")
    (run / "export" / "manifest.json").write_text(
        json.dumps({"artifacts": [{"format": "tzf", "path": "tzf"}]}), encoding="utf-8")
    return export


def test_models_and_runs_are_listed_only_with_the_library(tmp_path, monkeypatch):
    export = finished_run(tmp_path)
    monkeypatch.setenv("TINYASR_LIB", str(tmp_path / "none.so"))
    assert not [e for e in load_entries(CATALOG, tmp_path) if e.engine == "tinyasr"]
    (tmp_path / "lib.so").write_bytes(b"")
    monkeypatch.setenv("TINYASR_LIB", str(tmp_path / "lib.so"))
    found = {e.slug: e for e in load_entries(CATALOG, tmp_path) if e.engine == "tinyasr"}
    assert list(found) == ["tinyasr-bn", "tinyasr-ar", "r-tiny"]
    run = found["r-tiny"]
    assert (run.model, run.device, run.vram_mb) == (str(export), "cpu", 0)


def test_model_files_of_a_run_folder(tmp_path):
    (tmp_path / tinyasr_stt.VAD_FILE).write_bytes(b"v")
    assert tinyasr_stt.model_files(str(tmp_path), {}) == (tmp_path / "model.tzf.gz", tmp_path / tinyasr_stt.VAD_FILE)


@pytest.mark.parametrize("slug", ["tinyasr-bn", "tinyasr-ar"])
def test_real_model_hears_nothing_in_silence_and_noise(slug):
    base = pytest.importorskip("RealtimeSTT.transcription_engines.base")
    if not tinyasr_stt.available():
        pytest.skip("the library is not built")
    e = {x.slug: x for x in load_catalog(CATALOG)}[slug]
    eng = tinyasr_stt.TinyAsrEngine(base.TranscriptionEngineConfig(model=e.model, engine_options=e.options))
    noise = (np.random.default_rng(1).normal(size=2 * tinyasr_stt.SR) * 0.02).astype(np.float32)
    for audio in (np.zeros(tinyasr_stt.SR, dtype=np.float32), np.zeros(10, dtype=np.float32), noise):
        assert eng.transcribe(audio).text == ""


def test_a_language_the_model_lacks_is_refused_at_load():
    base = pytest.importorskip("RealtimeSTT.transcription_engines.base")
    if not tinyasr_stt.available():
        pytest.skip("the library is not built")
    e = {x.slug: x for x in load_catalog(CATALOG)}["tinyasr-bn"]
    with pytest.raises(base.TranscriptionEngineError, match="could not be loaded"):
        tinyasr_stt.TinyAsrEngine(base.TranscriptionEngineConfig(model=e.model, engine_options={**e.options, "lang": "ar"}))
