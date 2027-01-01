"""The small CPU Bangla STT (voicebot.bn.ctc_stt). The model itself is only used when it is already downloaded."""
import json

import numpy as np
import pytest

import voicebot.stt  # noqa: F401  (registers the engine, as the server does)
from voicebot.bn import ctc_stt
from voicebot.catalog import load_catalog
from voicebot.config import REPO_ROOT
from voicebot.stt import entry_kwargs

VOCAB = ["<blank>", " ", "আ", "ম", "ি", "।", ",", "?", "!"]


def entry():
    return {e.slug: e for e in load_catalog(REPO_ROOT / "server" / "voicebot" / "catalog.toml")}["bangla-ctc-small"]


def test_catalog_entry_uses_no_gpu_and_builds_recorder_kwargs():
    e = entry()
    assert (e.kind, e.role, e.engine, e.device, e.vram_mb) == ("stt", "final", "bangla_ctc", "cpu", 0)
    kw = entry_kwargs(e)
    assert kw["transcription_engine"] == "bangla_ctc" and kw["device"] == "cpu"
    assert len(kw["transcription_engine_options"]["revision"]) == 40   # a commit: a moved tag can't change the model


def test_ctc_text_collapses_repeats_blanks_spaces_and_double_marks():
    assert ctc_stt.ctc_text([0, 2, 2, 0, 3, 4, 4, 1, 1, 0, 1, 3, 0, 3, 5, 0, 7], VOCAB) == "আমি মম।"
    assert ctc_stt.ctc_text([0, 0], VOCAB) == ""


def test_noise_words_without_a_letter_are_dropped():
    assert ctc_stt.drop_noise("ে ে বা ।") == "বা।"
    assert ctc_stt.drop_noise("িে ে।") == "" and ctc_stt.drop_noise("। ?") == ""
    assert ctc_stt.drop_noise("ত।") == "" and ctc_stt.drop_noise("ম") == ""
    assert [ctc_stt.drop_noise(t) for t in ("না।", "জি", "ও", "৫")] == ["না।", "জি", "ও", "৫"]
    assert ctc_stt.drop_noise("হ্যাঁ, ১১ টায়।  ।") == "হ্যাঁ, ১১ টায়।"


def test_split_long_cuts_at_the_quiet_place_and_keeps_every_sample():
    audio = np.ones(20 * ctc_stt.SR, dtype=np.float32)
    audio[10 * ctc_stt.SR:int(10.4 * ctc_stt.SR)] = 0
    pieces = ctc_stt.split_long(audio)
    assert len(pieces) == 2 and 10 <= len(pieces[0]) / ctc_stt.SR <= 10.4
    assert sum(map(len, pieces)) == len(audio)
    assert len(ctc_stt.split_long(audio[: 15 * ctc_stt.SR])) == 1


def test_model_folder_takes_a_local_folder_without_the_network(tmp_path):
    assert ctc_stt.model_folder(str(tmp_path)) == tmp_path


def test_factory_reports_a_broken_model_folder(tmp_path):
    base = pytest.importorskip("RealtimeSTT.transcription_engines.base")
    from RealtimeSTT.transcription_engines.factory import create_transcription_engine

    (tmp_path / "vocab.json").write_text(json.dumps(VOCAB), encoding="utf-8")
    with pytest.raises(base.TranscriptionEngineError, match="could not be loaded"):
        create_transcription_engine("bangla_ctc", base.TranscriptionEngineConfig(model=str(tmp_path)))


def test_real_model_hears_nothing_in_silence():
    base = pytest.importorskip("RealtimeSTT.transcription_engines.base")
    pytest.importorskip("faster_whisper")
    from huggingface_hub import snapshot_download

    e = entry()
    try:
        snapshot_download(e.model, revision=e.options["revision"], allow_patterns=list(ctc_stt.FILES),
                          local_files_only=True)
    except FileNotFoundError:
        pytest.skip("the model is not downloaded")
    eng = ctc_stt.CtcSTTEngine(base.TranscriptionEngineConfig(model=e.model, engine_options=e.options))
    assert eng.transcribe(np.zeros(ctc_stt.SR, dtype=np.float32)).text == ""
    assert eng.transcribe(np.zeros(10, dtype=np.float32)).text == ""
