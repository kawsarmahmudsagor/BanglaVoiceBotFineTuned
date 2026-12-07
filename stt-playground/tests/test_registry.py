"""Run names in STT playground labels. registry.py is stdlib-only, so any Python with pytest runs this."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from registry import _run_entries  # noqa: E402


def _run(root: Path, rid: str, *, name=None, raw_name=None) -> Path:
    run = root / rid
    (run / "export" / "ct2").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"task": "asr", "backend": "hf",
                                                 "base_model": "openai/whisper-large-v3-turbo",
                                                 "datasets": {"train": {"name": "openslr53"}}}), encoding="utf-8")
    (run / "export" / "manifest.json").write_text(json.dumps({"artifacts": [{"path": "ct2", "format": "ct2"}]}),
                                                  encoding="utf-8")
    (run / "eval").mkdir()
    (run / "eval" / "results.json").write_text(json.dumps({"metrics": {"wer": 0.161}}), encoding="utf-8")
    if name is not None:
        raw_name = json.dumps({"run_id": rid, "name": name, "auto_name": name}, ensure_ascii=False)
    if raw_name is not None:
        (run / "name.json").write_text(raw_name, encoding="utf-8")
    return run


def test_unnamed_run_keeps_todays_label(tmp_path):
    [(label, _)] = _run_entries(_run(tmp_path, "r-5af3e11f"))
    assert label == "FT · Whisper · r-5af3e11f · openslr53 · ct2 export, eval WER 16.1%"


def test_named_run_label_starts_with_name_and_ends_with_id(tmp_path):
    [(label, ckpt)] = _run_entries(_run(tmp_path, "r-5af3e11f", name="STT · Whisper turbo · openslr53 · Nov 26"))
    assert label == "STT · Whisper turbo · openslr53 · Nov 26 · ct2 export, eval WER 16.1% (r-5af3e11f)"
    assert ckpt.endswith("ct2")


def test_corrupt_or_blank_name_keeps_todays_label(tmp_path):
    [(a, _)] = _run_entries(_run(tmp_path, "r-1", raw_name="{bad"))
    [(b, _)] = _run_entries(_run(tmp_path, "r-2", name="  "))
    assert a.startswith("FT · Whisper · r-1 ") and b.startswith("FT · Whisper · r-2 ")


def test_non_object_name_json_keeps_todays_label(tmp_path):
    for i, raw in enumerate(("null", "[]", '"x"')):
        [(label, _)] = _run_entries(_run(tmp_path, f"r-{i}", raw_name=raw))
        assert label.startswith(f"FT · Whisper · r-{i} ")
