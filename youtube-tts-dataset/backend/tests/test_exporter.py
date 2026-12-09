import csv
import json

import numpy as np
import pytest
import soundfile as sf

from ytds.exporter import UnreviewedTranslated, export_dataset, exportable
from ytds.runner import vocals_path
from ytds.store import Store

SR = 44100


@pytest.fixture
def env(tmp_path):
    store = Store(tmp_path / "ytds.db")
    ds = store.create_dataset("ds", "Speaker One")
    store.add_video(ds, "vid1", "http://x/vid1")
    store.update_video(ds, "vid1", title="T", channel="C", upload_date="20240101", license="cc")
    rng = np.random.default_rng(0)
    t = np.arange(SR * 30) / SR
    y = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.02 * rng.standard_normal(len(t))).astype("float32")
    p = vocals_path(tmp_path, ds, "vid1")
    p.parent.mkdir(parents=True)
    sf.write(p, y, SR)
    return store, ds, tmp_path


def _add(store, ds, specs):
    clips = []
    for i, (status, src, text) in enumerate(specs):
        clips.append({"id": f"vid1_{i:04d}", "video_id": "vid1", "idx": i, "start_s": 1.0 + i * 5,
                      "end_s": 4.0 + i * 5, "status": status, "text_final": text, "text_source": src,
                      "no_punct": 0})
    store.replace_clips(ds, "vid1", clips)


def _run(env, out="out", **kw):
    store, ds, tmp = env
    calls = []
    s = export_dataset(store, ds, tmp / out, lambda d, t: calls.append((d, t)), data_dir=tmp, **kw)
    return s, calls, tmp / out


def test_export_layout(env):
    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক"), ("approved", "stt", "দুই"), ("auto", "stt", "তিন")])
    s, calls, out = _run(env)
    with open(out / "metadata.csv", encoding="utf-8", newline="") as fh:
        assert fh.readline().rstrip("\n") == "file,text,speaker,split"
        fh.seek(0)
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 and {r["speaker"] for r in rows} == {"Speaker One"}
    for r in rows:
        info = sf.info(out / r["file"])
        assert (info.samplerate, info.channels, info.subtype) == (24000, 1, "PCM_16")
    assert calls == [(1, 3), (2, 3), (3, 3)]
    assert not out.with_suffix(".tmp").exists()


def test_refuses_unreviewed_translated(env):
    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক"), ("needs_review", "translated", "দুই")])
    with pytest.raises(UnreviewedTranslated) as e:
        _run(env)
    assert e.value.count == 1
    assert [c["id"] for c in exportable(store, ds)[0]] == ["vid1_0000"]
    s, _, out = _run(env, skip_unreviewed_translated=True)
    assert s["clips"] == 1 and s["unreviewed_translated_skipped"] == 1
    with open(out / "metadata.csv", encoding="utf-8", newline="") as fh:
        assert [r["text"] for r in csv.DictReader(fh)] == ["এক"]
    curation = json.loads((out / "curation.json").read_text(encoding="utf-8"))
    assert curation["counts"]["unreviewed_translated_skipped"] == 1


def test_new_pipeline_clips_export_only_when_approved(env):
    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক"), ("needs_review", "stt", "দুই"), ("approved", "stt", "তিন"),
                     ("auto", "stt", "চার"), ("flagged", "stt", "পাঁচ"), ("rejected", "stt", "ছয়"),
                     ("dropped", "stt", "সাত")])
    for i in range(1, 7):  # clips 1-6 come from the new pipeline (a model pick); clip 0 is a legacy auto clip
        store.update_clip(ds, f"vid1_{i:04d}", text_pick="b")
    clips, n = exportable(store, ds)
    assert [c["id"] for c in clips] == ["vid1_0000", "vid1_0002"] and n == 3  # needs_review, auto, flagged
    with pytest.raises(UnreviewedTranslated) as e:
        _run(env)
    assert e.value.count == 3
    s, _, out = _run(env, skip_unreviewed_translated=True)
    assert s["clips"] == 2 and s["unreviewed_translated_skipped"] == 3
    with open(out / "metadata.csv", encoding="utf-8", newline="") as fh:
        assert sorted(r["text"] for r in csv.DictReader(fh)) == sorted(["এক", "তিন"])


def test_flagged_unapproved_excluded(env):
    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক"), ("flagged", "stt", "দুই"), ("rejected", "stt", "তিন"),
                     ("dropped", "stt", "চার"), ("approved", "stt", "")])
    clips, n = exportable(store, ds)
    assert [c["id"] for c in clips] == ["vid1_0000"] and n == 0
    s, _, _ = _run(env)
    assert s["clips"] == 1 and s["empty_text_excluded"] == 1


def test_curation_has_provenance_and_commercial_false(env):
    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক"), ("approved", "translated", "দুই"), ("dropped", "stt", "x")])
    store.update_clip(ds, "vid1_0002", drop_reason="dnsmos")
    store.update_clip(ds, "vid1_0001", no_punct=1)
    _, _, out = _run(env)
    cur = json.loads((out / "curation.json").read_text(encoding="utf-8"))
    assert cur["commercial_use"] is False and cur["tool"] == "youtube-tts-dataset"
    assert cur["git_commit"] and cur["exported_at"] and cur["thresholds"]["min_bn_ratio"] == 0.5
    assert cur["counts"]["total_clips"] == 2 and cur["counts"]["no_punct"] == 1
    assert cur["counts"]["text_source"] == {"stt": 1, "translated": 1}
    v = cur["videos"][0]
    assert v["url"] == "http://x/vid1" and v["license"] == "cc" and v["clips_kept"] == 2
    assert v["seconds_dropped"] == {"dnsmos": 3.0}
    assert cur["validation_dropped"] == 0


def test_validation_failure_drops_row_and_wav(env, monkeypatch):
    from app.datasets import validate_audio as va

    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক"), ("auto", "stt", "দুই"), ("auto", "stt", "তিন")])
    real = va.validate_audio

    def corrupting(root, task, **kw):
        (root / "wavs" / "vid1_0001.wav").write_bytes(b"not audio")
        return real(root, task, **kw)

    monkeypatch.setattr(va, "validate_audio", corrupting)
    s, _, out = _run(env)
    with open(out / "metadata.csv", encoding="utf-8", newline="") as fh:
        files = [r["file"] for r in csv.DictReader(fh)]
    assert files == ["wavs/vid1_0000.wav", "wavs/vid1_0002.wav"]
    assert not (out / "wavs" / "vid1_0001.wav").exists()
    assert s["validation_dropped"] == 1
    cur = json.loads((out / "curation.json").read_text(encoding="utf-8"))
    assert cur["validation_dropped"] == 1 and cur["counts"]["total_clips"] == 2


def test_whole_dataset_validation_error_raises(env, monkeypatch):
    from app.datasets import validate_audio as va
    from app.datasets.report import Issue, Report

    store, ds, _ = env
    _add(store, ds, [("auto", "stt", "এক")])
    rep = Report()
    rep.add_error(Issue("missing_column", "metadata.csv has no 'speaker' column"))
    monkeypatch.setattr(va, "validate_audio", lambda root, task, **kw: (rep, []))
    with pytest.raises(RuntimeError):
        _run(env)


def test_zero_rows_aborts_and_keeps_previous_export(env):
    store, ds, tmp = env
    _add(store, ds, [("auto", "stt", "এক")])
    _, _, out = _run(env)
    before = (out / "metadata.csv").read_bytes()
    vocals_path(tmp, ds, "vid1").unlink()
    with pytest.raises(Exception):
        _run(env)
    assert (out / "metadata.csv").read_bytes() == before
    assert not (tmp / "out.tmp").exists()


def test_curation_models_lists_recorded_model_ids(env):
    from ytds.config import Settings

    store, ds, tmp = env
    _add(store, ds, [("auto", "stt", "এক")])
    store.update_video(ds, "vid1", model_a="whisper-bn-ft1", model_b="qwen3-asr-bn-sayedshaun")
    store.add_video(ds, "vid2", "http://x/vid2")  # nothing exported from it
    store.update_video(ds, "vid2", model_a="whisper-bn-mozilla", model_b="qwen3-asr-bn-ft1")
    _, _, out = _run(env, settings=Settings(data_dir=tmp, whisper_ft1_path="W1"))
    models = json.loads((out / "curation.json").read_text(encoding="utf-8"))["models"]
    assert "fallback" not in models
    assert models["model_a"] == [{"id": "whisper-bn-ft1", "source": "W1"}]
    assert models["model_b"] == [{"id": "qwen3-asr-bn-sayedshaun", "source": "SayedShaun/Qwen3-ASR-0.6B-Bengali"}]
    assert models["separation"] == "htdemucs" and models["vad"] == "silero-vad"


def test_trimmed_clip_exports_only_its_span(env):
    """A trim is mid-speech: the export must not pad past it into the cut-off audio (untrimmed clips keep the pad)."""
    store, ds, _ = env
    _add(store, ds, [("approved", "stt", "এক"), ("approved", "stt", "দুই")])
    store.update_clip(ds, "vid1_0000", start_s=1.5, end_s=3.0, cut_from_start_s=1.0, cut_from_end_s=4.0,
                      cut_from_text="এক দুই")
    _, _, out = _run(env)
    with open(out / "metadata.csv", encoding="utf-8", newline="") as fh:
        files = {r["text"]: r["file"] for r in csv.DictReader(fh)}
    assert sf.info(out / files["এক"]).duration == pytest.approx(1.5, abs=0.01)
    assert sf.info(out / files["দুই"]).duration == pytest.approx(3.3, abs=0.01)


def _generated(store, ds, tmp, approved=("approved", "approved"), vid="sheet_x", source="sheet", conv="c1"):
    """An ElevenLabs batch: clips with a prepared take each (1.2 s speech + the 0.3 s end pause)."""
    from ytds.runner import video_dir

    store.add_video(ds, vid, f"{source}:x", origin="elevenlabs", source=source, status="done")
    store.update_video(ds, vid, title="x.xlsx", stability=0.5)
    clips = []
    for i, status in enumerate(approved):
        t = np.arange(int(24000 * 1.2)) / 24000
        y = np.concatenate([0.3 * np.sin(2 * np.pi * 220 * t), np.zeros(int(0.3 * 24000))]).astype("float32")
        rel = f"clips/{i:04d}_c1_{i + 1}_t1.wav"
        p = video_dir(tmp, ds, vid) / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, y, 24000, subtype="PCM_16")
        clips.append({"id": f"{vid}_{i:04d}", "video_id": vid, "idx": i, "start_s": 0.0, "end_s": len(y) / 24000,
                      "status": status, "text_final": f"লাইন {i} {vid}", "text_src": f"line {i} {vid}", "conv": conv,
                      "turn": i + 1, "gen_state": "done", "checked": 1})
    store.replace_clips(ds, vid, clips)
    for i in range(len(approved)):
        n = store.add_take(ds, f"{vid}_{i:04d}", seed=7 + i, raw_file=f"tts/{i}.pcm", fmt="pcm_24000", chars=6)
        store.update_take(ds, f"{vid}_{i:04d}", n, wav_file=f"clips/{i:04d}_c1_{i + 1}_t1.wav", cer=0.05 * i)


@pytest.fixture
def el_env(tmp_path):
    store = Store(tmp_path / "ytds.db")
    ds = store.create_dataset("lina", "Farhan", kind="elevenlabs", voice_id="v1", voice_name="Farhan",
                              tts_model="eleven_v3")
    _generated(store, ds, tmp_path)
    return store, ds, tmp_path


def test_export_generated_clip_keeps_end_pause(el_env):
    store, ds, _ = el_env
    _, _, out = _run(el_env)
    with open(out / "metadata.csv", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert sorted(r["text"] for r in rows) == ["লাইন 0 sheet_x", "লাইন 1 sheet_x"]
    for r in rows:
        y, sr = sf.read(out / r["file"])
        assert sr == 24000 and len(y) / sr == pytest.approx(1.5, abs=0.01)
        assert np.abs(y[-int(0.25 * sr):]).max() < 1e-3


def test_export_generated_only_approved(el_env):
    store, ds, tmp = el_env
    store.update_clip(ds, "sheet_x_0001", status="needs_review")
    with pytest.raises(UnreviewedTranslated):
        _run(el_env)
    s, _, out = _run(el_env, skip_unreviewed_translated=True)
    assert s["clips"] == 1


def test_export_curation_marks_synthetic(el_env):
    store, ds, _ = el_env
    _, _, out = _run(el_env)
    cur = json.loads((out / "curation.json").read_text(encoding="utf-8"))
    assert cur["source"] == "elevenlabs" and cur["synthetic"] is True
    assert cur["tts"] == {"model": "eleven_v3", "voice_id": "v1", "voice_name": "Farhan"}
    assert cur["clips"][1] == {"id": "sheet_x_0001", "conv": "c1", "turn": 2, "take": 1, "seed": 8, "stability": 0.5,
                               "text_src": "line 1 sheet_x", "scribe_cer": 0.05, "checked": True,
                               "input": "sheet"}
    assert len(cur["clips"]) == 2


def test_youtube_curation_has_no_synthetic_keys(env):
    store, ds, _ = env
    _add(store, ds, [("approved", "stt", "এক")])
    _, _, out = _run(env)
    cur = json.loads((out / "curation.json").read_text(encoding="utf-8"))
    assert not {"source", "synthetic", "tts", "clips"} & cur.keys()


def test_export_trimmed_generated_clip_ends_with_the_end_pause(el_env):
    store, ds, _ = el_env
    store.update_clip(ds, "sheet_x_0000", start_s=0.2, end_s=1.0, cut_from_start_s=0.0, cut_from_end_s=1.5,
                      cut_from_text="লাইন 0")  # cut mid-speech: the 0.3 s tail is gone
    store.update_clip(ds, "sheet_x_0001", end_s=1.4, cut_from_start_s=0.0, cut_from_end_s=1.5,
                      cut_from_text="লাইন 1")  # cut inside the tail: 0.2 s of it left
    _, _, out = _run(el_env)
    for name, secs in (("sheet_x_0000", 0.8 + 0.3), ("sheet_x_0001", 1.2 + 0.3)):
        y, sr = sf.read(out / "wavs" / f"{name}.wav")
        assert len(y) / sr == pytest.approx(secs, abs=0.01)
        assert np.abs(y[-int(0.29 * sr):]).max() < 1e-3


def test_export_curation_marks_transcript_clips(el_env):
    store, ds, tmp = el_env
    _generated(store, ds, tmp, approved=("approved",), vid="text_y", source="transcript", conv="sonya.txt")
    _, _, out = _run(el_env)
    cur = json.loads((out / "curation.json").read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in cur["clips"]}
    assert by_id["sheet_x_0000"]["input"] == "sheet"
    assert (by_id["text_y_0000"]["input"], by_id["text_y_0000"]["conv"]) == ("transcript", "sonya.txt")
