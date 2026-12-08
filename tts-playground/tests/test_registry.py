import json
import os
from pathlib import Path

import pytest

import registry as reg
from registry import (BANGLA_DOC_REFS, BASE_MODELS, BUILTIN_REF, FAMILY_DOC_REFS, Ref, RefUnavailable, Remote,
                      fetch_ref, ref_wav, refs_for, registry)

N = len(BASE_MODELS)
BANGLA = BANGLA_DOC_REFS[0].label
F5_DOC = FAMILY_DOC_REFS["f5"][0].label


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
    assert labels[:N] == [e.label for e in BASE_MODELS]
    assert labels[N:] == ["FT · cosyvoice · data farhan · r-2 · final",
                          "FT · IndicF5 (ai4bharat) · data farhan · r-1 · f5-ckpt export, eval CER 4.1%"]


def test_chatterbox_run_export_listed(runs):
    r6 = runs / "r-6"
    _w(r6 / "config.json", json.dumps({"task": "tts", "backend": "chatterbox", "base_model": "BosonLab/chatterbox-bangla",
                                        "datasets": {"train": {"name": "farhan"}}}))
    _w(r6 / "export" / "manifest.json", json.dumps({"artifacts": [{"format": "chatterbox-dir", "path": "chatterbox-dir",
                                                                    "serve_with": "chatterbox"}]}))
    _w(r6 / "export" / "chatterbox-dir" / "t3_cfg.safetensors")
    _w(r6 / "export" / "chatterbox-dir" / "refs" / "a.wav")
    _w(r6 / "export" / "chatterbox-dir" / "refs" / "a.txt", "hello")
    e = next(e for e in registry(runs) if e.run == "r-6")
    assert e.family == "chatterbox" and e.ckpt == str(r6 / "export" / "chatterbox-dir")
    assert [r.label for r in refs_for(e, [e])[:1]] == ["Dataset voice · a (farhan)"]


def test_registry_skips_broken_runs(runs):
    assert not any(e.run in ("r-3", "r-4", "r-5") for e in registry(runs))


def test_run_failed_suffix(runs):
    _w(runs / "r-2" / "status.json", json.dumps({"phase": "train", "message": "Killed by OOM"}))
    assert registry(runs)[N].label.endswith(" · run failed")
    _w(runs / "r-2" / "status.json", json.dumps({"phase": "export", "message": "failed"}))
    assert not registry(runs)[N].label.endswith(" · run failed")


def test_non_dict_json_is_ignored(runs):
    _w(runs / "r-1" / "export" / "manifest.json", "[1, 2]")
    _w(runs / "r-1" / "eval" / "results.json", "null")
    _w(runs / "r-2" / "status.json", "[]")
    es = registry(runs)
    assert [e.run for e in es[N:]] == ["r-2"]
    _w(runs / "r-1" / "export" / "manifest.json", '{"artifacts": [null, 3]}')
    assert [e.run for e in registry(runs)[N:]] == ["r-2"]


def test_refs_need_transcript(runs):
    f5 = next(e for e in registry(runs) if e.run == "r-1")
    assert [r.label for r in refs_for(f5, registry(runs))] == ["Dataset voice · default (farhan)", BANGLA, F5_DOC]


def test_prepared_refs_fallback(runs):
    cv = next(e for e in registry(runs) if e.run == "r-2")
    assert refs_for(cv, registry(runs))[0].text == "<spk transcript>"


def test_base_model_lists_all_run_refs(runs):
    es = registry(runs)
    labels = [r.label for r in refs_for(es[0], es)]
    assert labels[:2] == [BANGLA, F5_DOC]
    assert sorted(labels[2:]) == ["Dataset voice · default (farhan, run r-1)", "Dataset voice · spk (farhan, run r-2)"]


def test_chatterbox_base_offers_builtin_voice_first(runs):
    es = registry(runs)
    cb = next(e for e in es if e.family == "chatterbox")
    assert cb.ckpt == "BosonLab/chatterbox-bangla"
    assert [r.label for r in refs_for(cb, es)][:2] == [BUILTIN_REF.label, BANGLA]


def test_only_chatterbox_gets_builtin(runs):
    es = registry(runs)
    for e in es:
        if e.family != "chatterbox":
            assert not any(r.builtin for r in refs_for(e, es)), e.label


def test_cosyvoice_base_docs_refs(runs):
    es = registry(runs)
    cv = next(e for e in es if e.family == "cosyvoice" and e.run is None)
    refs = refs_for(cv, es)
    assert [r.label for r in refs[:2]] == [BANGLA, FAMILY_DOC_REFS["cosyvoice"][0].label]
    assert all(r.text for r in refs[:2])


def test_doc_refs_are_pinned():
    for ref in BANGLA_DOC_REFS + [r for rs in FAMILY_DOC_REFS.values() for r in rs]:
        pin = ref.remote.revision if ref.remote.repo else ref.remote.path
        assert len(ref.remote.revision if ref.remote.repo else "x" * 40) == 40 and pin != "main", ref.label


def test_fetch_ref_downloads_url_once(tmp_path, monkeypatch):
    src = tmp_path / "src" / "prompt.wav"
    src.parent.mkdir()
    src.write_bytes(b"RIFF")
    monkeypatch.setattr(reg, "REF_CACHE", tmp_path / "cache")
    ref = Ref("doc", None, "t", Remote("", src.as_uri()))
    got = fetch_ref(ref)
    assert got.wav.name == "prompt.wav" and got.wav.read_bytes() == b"RIFF" and got.remote is None
    assert got.label == "doc" and got.text == "t"
    src.unlink()  # cached: no second download
    assert fetch_ref(ref).wav == got.wav


def test_fetch_ref_hf(monkeypatch, tmp_path):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download",
                        lambda repo, path, revision: calls.append((repo, path, revision)) or str(tmp_path / "x.wav"))
    got = fetch_ref(Ref("doc", None, "t", Remote("org/model", "a/x.wav", "abc")))
    assert calls == [("org/model", "a/x.wav", "abc")] and got.wav == tmp_path / "x.wav"


def test_fetch_ref_failure(tmp_path):
    ref = Ref("doc", None, "t", Remote("", (tmp_path / "missing.wav").as_uri()))
    with pytest.raises(RefUnavailable, match="could not download the reference clip 'doc'"):
        fetch_ref(ref)


def test_fetch_ref_local_unchanged(tmp_path):
    ref = Ref("spk", tmp_path / "a.wav", "t")
    assert fetch_ref(ref) is ref and fetch_ref(BUILTIN_REF) is BUILTIN_REF


def test_ref_wav():
    assert ref_wav(BUILTIN_REF) == ""
    assert ref_wav(Ref("spk", Path("/a.wav"), "t")) == str(Path("/a.wav"))


def test_run_label_names_base_model_and_recipe(runs):
    cfg = json.loads((runs / "r-2" / "config.json").read_text())
    cfg.update(base_model="kawshikbuet17/bengali-cosyvoice3-tts", name="cosy-farhan-llm")
    _w(runs / "r-2" / "config.json", json.dumps(cfg))
    label = next(e for e in registry(runs) if e.run == "r-2").label
    assert label == "FT · Bengali CosyVoice3 (kawshikbuet17) · recipe cosy-farhan-llm · data farhan · r-2 · final"


def test_model_name_unknown_base():
    assert reg.model_name("org/other", "f5") == "org/other"
    assert reg.model_name(None, "f5") == "f5"


def _wav(path, seconds, sr=24000):
    import numpy as np
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(seconds * sr), dtype="float32"), sr)
    return path


def test_dataset_voice_label_shows_clip_length(runs):
    refs = runs / "r-1" / "export" / "f5-ckpt" / "refs"
    _wav(refs / "default.wav", 18.35)
    entry = next(e for e in registry(runs) if e.run == "r-1")
    assert refs_for(entry, [])[0].label == "Dataset voice · default (farhan, 18.4 s)"


def test_f5_reference_over_12_s_warns(tmp_path):
    long, short = _wav(tmp_path / "long.wav", 12.5), _wav(tmp_path / "short.wav", 8.3)
    msg = reg.ref_warning("f5", Ref("x", long, "t"))
    assert msg and "12.5 s" in msg and "12 s" in msg
    assert reg.ref_warning("f5", Ref("x", short, "t")) is None
    assert reg.ref_warning("chatterbox", Ref("x", long, "t")) is None  # only F5 cuts the clip
    assert reg.ref_warning("f5", None) is None
    assert reg.ref_warning("f5", BUILTIN_REF) is None
    assert reg.ref_warning("f5", Ref("x", tmp_path / "missing.wav", "t")) is None


# ---- readable run names (name.json, written by the platform) --------------------------------------------------------

def _keep_mtime(path, fn):
    st = path.stat()
    fn()
    os.utime(path, (st.st_atime, st.st_mtime))  # registry sorts runs by dir mtime


def _named(runs, rid, name):
    _keep_mtime(runs / rid, lambda: (runs / rid / "name.json").write_text(
        json.dumps({"run_id": rid, "name": name, "auto_name": name}, ensure_ascii=False), encoding="utf-8"))


def test_run_label_uses_name_json(runs):
    _named(runs, "r-1", "Farhan · IndicF5 · from base · Dec 4")
    labels = [e.label for e in registry(runs)[N:]]
    assert labels == ["FT · cosyvoice · data farhan · r-2 · final",
                      "Farhan · IndicF5 · from base · Dec 4 · f5-ckpt export, eval CER 4.1% (r-1)"]
    assert next(e for e in registry(runs) if e.run == "r-1").run_name == "Farhan · IndicF5 · from base · Dec 4"


def test_named_failed_run_keeps_suffix_before_id(runs):
    _named(runs, "r-2", "Cosy")
    _w(runs / "r-2" / "status.json", json.dumps({"phase": "train", "message": "Killed by OOM"}))
    assert registry(runs)[N].label == "Cosy · final · run failed (r-2)"


def test_corrupt_name_json_keeps_todays_label(runs):
    _keep_mtime(runs / "r-1", lambda: _w(runs / "r-1" / "name.json", "{not json"))
    _keep_mtime(runs / "r-2", lambda: _w(runs / "r-2" / "name.json", json.dumps({"run_id": "r-2", "name": "  "})))
    labels = [e.label for e in registry(runs)[N:]]
    assert labels == ["FT · cosyvoice · data farhan · r-2 · final",
                      "FT · IndicF5 (ai4bharat) · data farhan · r-1 · f5-ckpt export, eval CER 4.1%"]


def test_other_models_list_named_run_clips_by_name(runs):
    _named(runs, "r-1", "Farhan · IndicF5")
    es = registry(runs)
    labels = [r.label for r in refs_for(es[0], es)]
    assert "Dataset voice · default (Farhan · IndicF5, r-1)" in labels
    assert "Dataset voice · spk (farhan, run r-2)" in labels


# ---- built-in voices (voices/<speaker>.pt next to the Chatterbox weights) -------------------------------------------

def _chatterbox_run(runs, rid="r-7", voices=("Sonya", "Farhan(premium)")):
    run = runs / rid
    _w(run / "config.json", json.dumps({"task": "tts", "backend": "chatterbox", "base_model": "BosonLab/chatterbox-bangla",
                                        "datasets": {"train": {"name": "farhan-sonya"}}}))
    _w(run / "export" / "manifest.json", json.dumps({"artifacts": [{"format": "chatterbox-dir", "path": "cb"}]}))
    _w(run / "export" / "cb" / "refs" / "Sonya.wav")
    _w(run / "export" / "cb" / "refs" / "Sonya.txt", "hello")
    for v in voices:
        _w(run / "export" / "cb" / "voices" / f"{v}.pt")
    os.utime(run, (5000, 5000))
    return rid


def test_run_lists_its_model_voices_first(runs):
    rid = _chatterbox_run(runs)
    es = registry(runs)
    refs = refs_for(next(e for e in es if e.run == rid), es)
    assert [r.label for r in refs[:3]] == ["Model voice · Farhan(premium)", "Model voice · Sonya",
                                          "Dataset voice · Sonya (farhan-sonya)"]
    assert [r.model_voice for r in refs[:3]] == [True, True, False]
    assert refs[0].wav.name == "Farhan(premium).pt" and refs[0].text == ""
    assert ref_wav(refs[0]).endswith("Farhan(premium).pt")


def test_other_models_never_list_a_runs_model_voices(runs):
    _chatterbox_run(runs)
    es = registry(runs)
    listed = [r for e in es[:N] for r in refs_for(e, es)]
    assert not any(r.model_voice or (r.wav is not None and r.wav.suffix == ".pt") for r in listed)
    assert any(r.label == "Dataset voice · Sonya (farhan-sonya, run r-7)" for r in listed)  # its clip still is
