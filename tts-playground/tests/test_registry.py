import json
import os

import pytest

from registry import BASE_MODELS, registry, refs_for


def _w(p, text=""):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    r1 = root / "r-1"
    _w(r1 / "config.json", json.dumps({"task": "tts", "backend": "f5", "base_model": "ai4bharat/IndicF5",
                                        "datasets": {"train": {"name": "farhan"}}}))
    _w(r1 / "export" / "manifest.json", json.dumps({"artifacts": [{"format": "f5-ckpt", "path": "f5-ckpt"}]}))
    refs = r1 / "export" / "f5-ckpt" / "refs"
    _w(refs / "default.wav")
    _w(refs / "default.txt", "hello")
    _w(refs / "orphan.wav")
    _w(r1 / "eval" / "results.json", json.dumps({"metrics": {"cer": 0.0412}}))

    r2 = root / "r-2"
    _w(r2 / "config.json", json.dumps({"task": "tts", "backend": "cosyvoice",
                                        "datasets": {"train": {"name": "farhan"}}}))
    _w(r2 / "checkpoints" / "final" / ".complete")
    prep = tmp_path / "prep"
    _w(prep / "refs" / "spk.wav")
    _w(prep / "refs" / "spk.txt", "<spk transcript>")
    _w(r2 / "prepared_refs.json", json.dumps([{"role": "train", "path": str(prep)}]))

    _w(root / "r-3" / "config.json", json.dumps({"task": "asr", "backend": "whisper"}))
    _w(root / "r-4" / "config.json", "{not json")
    _w(root / "r-5" / "config.json", json.dumps({"task": "tts", "backend": "f5"}))
    os.utime(r1, (1000, 1000))
    os.utime(r2, (2000, 2000))
    return root


def test_registry_lists_base_then_tts_runs(runs):
    labels = [e.label for e in registry(runs)]
    assert labels[:3] == [e.label for e in BASE_MODELS]
    assert labels[3:] == ["FT · cosyvoice · r-2 · farhan · final",
                          "FT · f5 · r-1 · farhan · f5-ckpt export, eval CER 4.1%"]


def test_registry_skips_broken_runs(runs):
    assert not any(e.run in ("r-3", "r-4", "r-5") for e in registry(runs))


def test_run_failed_suffix(runs):
    _w(runs / "r-2" / "status.json", json.dumps({"phase": "train", "message": "Killed by OOM"}))
    assert registry(runs)[3].label.endswith(" · run failed")
    _w(runs / "r-2" / "status.json", json.dumps({"phase": "export", "message": "failed"}))
    assert not registry(runs)[3].label.endswith(" · run failed")


def test_non_dict_json_is_ignored(runs):
    _w(runs / "r-1" / "export" / "manifest.json", "[1, 2]")
    _w(runs / "r-1" / "eval" / "results.json", "null")
    _w(runs / "r-2" / "status.json", "[]")
    es = registry(runs)
    assert [e.run for e in es[3:]] == ["r-2"]
    _w(runs / "r-1" / "export" / "manifest.json", '{"artifacts": [null, 3]}')
    assert [e.run for e in registry(runs)[3:]] == ["r-2"]


def test_refs_need_transcript(runs):
    f5 = next(e for e in registry(runs) if e.run == "r-1")
    assert [r.label for r in refs_for(f5, registry(runs))] == ["default"]


def test_prepared_refs_fallback(runs):
    cv = next(e for e in registry(runs) if e.run == "r-2")
    assert refs_for(cv, registry(runs))[0].text == "<spk transcript>"


def test_base_model_lists_all_run_refs(runs):
    es = registry(runs)
    assert sorted(r.label for r in refs_for(es[0], es)) == ["default (r-1)", "spk (r-2)"]
