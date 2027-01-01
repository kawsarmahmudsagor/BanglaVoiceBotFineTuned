import datetime as dt
import json

import pyarrow as pa
import pyarrow.parquet as pq

from app.run_names import auto_name, date_part, model_part, read_speakers, uniquify, who_part, write_name_file

DEC7 = dt.datetime(2026, 12, 7, 23, 0, tzinfo=dt.timezone.utc)
DEC4 = dt.datetime(2026, 12, 4, 9, 0, tzinfo=dt.timezone.utc)


def test_who_part_tts_speakers():
    assert who_part("tts", ["Farhan(premium)"], "khalid-farhan") == "Farhan"
    assert who_part("tts", ["Sonya", "Farhan(premium)"], "x") == "Farhan + Sonya"
    assert who_part("tts", ["Sonya", "Sonya"], "x") == "Sonya"


def test_who_part_falls_back_to_dataset():
    assert who_part("tts", [], "kobra-sonya") == "kobra-sonya"
    assert who_part("tts", ["default"], "d") == "d"
    assert who_part("tts", ["", None], "d") == "d"


def test_who_part_stt():
    assert who_part("asr", ["a"], "d") == "STT"


def test_model_part():
    assert model_part("ai4bharat/IndicF5", "f5", "full") == "IndicF5"
    assert model_part("BosonLab/chatterbox-bangla", "chatterbox", "lora") == "Chatterbox LoRA"
    assert model_part("FunAudioLLM/CosyVoice3-0.5B", "cosyvoice", "full") == "CosyVoice"
    assert model_part("openai/whisper-large-v3-turbo", "hf", "full") == "Whisper turbo"
    assert model_part("openai/whisper-small", "hf", "full") == "Whisper"
    assert model_part("Qwen/Qwen3-ASR-0.6B", "qwen-asr", "full") == "Qwen3-ASR"
    assert model_part("nvidia/x", "nemo", None) == "FastConformer"
    assert model_part("TelegramMessenger/TinyASR", "tinyasr", "full") == "tinyasr"
    assert model_part("org/foo-bar", "x", None) == "foo-bar"


def test_date_part():
    assert date_part(DEC7) == "Dec 7"
    assert date_part(dt.datetime(2026, 11, 26)) == "Nov 26"


def test_auto_name_tts():
    common = dict(task="tts", speakers=["Sonya"], dataset="kobra-sonya", base_model="ai4bharat/IndicF5",
                  backend="f5", method="full", created=DEC7)
    assert auto_name(**common, parent=None) == "Sonya · IndicF5 · from base · Dec 7"
    assert auto_name(**common, parent=("Farhan", DEC4)) == "Sonya · IndicF5 · from Farhan Dec 4 · Dec 7"


def test_auto_name_stt():
    common = dict(task="asr", speakers=[], base_model="openai/whisper-large-v3-turbo", backend="hf", method="full",
                  created=dt.datetime(2026, 11, 26))
    assert auto_name(**common, dataset="openslr53", parent=None) == "STT · Whisper turbo · openslr53 · Nov 26"
    assert (auto_name(**common, dataset="d", parent=("STT", dt.datetime(2026, 11, 25)))
            == "STT · Whisper turbo · d · from STT Nov 25 · Nov 26")


def test_uniquify():
    assert uniquify("a", {"a", "a (2)"}) == "a (3)"
    assert uniquify("b", {"a"}) == "b"


def test_write_name_file(tmp_path):
    d = tmp_path / "runs" / "r-1"
    write_name_file(d, "r-1", "Sonya · IndicF5", "Sonya · IndicF5")
    data = json.loads((d / "name.json").read_text(encoding="utf-8"))
    assert data == {"run_id": "r-1", "name": "Sonya · IndicF5", "auto_name": "Sonya · IndicF5"}
    assert "·" in (d / "name.json").read_text(encoding="utf-8")  # not escaped


def test_read_speakers(tmp_path):
    pq.write_table(pa.table({"file": ["a", "b", "c"], "speaker": ["Sonya", "Farhan(premium)", "Sonya"]}),
                   tmp_path / "manifest.parquet")
    assert read_speakers(str(tmp_path)) == ["Farhan(premium)", "Sonya"]
    assert read_speakers(str(tmp_path / "missing")) == []
    pq.write_table(pa.table({"file": ["a"]}), tmp_path / "manifest.parquet")
    assert read_speakers(str(tmp_path)) == []


def test_who_part_other_tasks_use_the_task_name():
    assert who_part("llm-sft", [], "d") == "LLM-SFT"
