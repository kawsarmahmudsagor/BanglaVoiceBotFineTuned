import json

import runlog


def test_log_writes_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "LOG_PATH", tmp_path / "t.jsonl")
    runlog.log("speak", text="আমি", gpu="X")
    rec = json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8"))
    assert rec["event"] == "speak" and rec["text"] == "আমি" and rec["gpu"] == "X"
