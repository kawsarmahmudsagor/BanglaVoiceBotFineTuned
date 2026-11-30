import json

import runlog


def test_log_writes_jsonl(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "LOG_PATH", tmp_path / "t.jsonl")
    runlog.log("speak", text="আমি", gpu="X")
    rec = json.loads((tmp_path / "t.jsonl").read_text(encoding="utf-8"))
    assert rec["event"] == "speak" and rec["text"] == "আমি" and rec["gpu"] == "X"


def test_log_never_raises_on_odd_values(tmp_path, monkeypatch):
    monkeypatch.setattr(runlog, "LOG_PATH", tmp_path / "t.jsonl")
    runlog.log("speak", obj=object(), p=tmp_path)  # default=str
    cyc = {}
    cyc["self"] = cyc
    runlog.log("speak", cyc=cyc)  # circular: ValueError is swallowed
    lines = (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["event"] == "speak"
