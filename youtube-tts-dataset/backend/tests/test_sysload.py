from fastapi.testclient import TestClient

from ytds import sysload
from ytds.api import create_app
from ytds.config import Settings
from ytds.store import Store


def test_parse_nvidia_smi_reads_each_gpu_and_tolerates_na():
    out = "NVIDIA GeForce RTX 4060, 97, 7168, 8188, 66\nOld Card, [N/A], 512, 1024, [N/A]\nbad line\n"
    gpus = sysload.parse_nvidia_smi(out)
    assert gpus == [
        {"name": "NVIDIA GeForce RTX 4060", "util_pct": 97.0, "mem_used_gb": 7.0, "mem_total_gb": 8.0, "temp_c": 66.0},
        {"name": "Old Card", "util_pct": None, "mem_used_gb": 0.5, "mem_total_gb": 1.0, "temp_c": None},
    ]


def test_snapshot_without_gpu_has_empty_list():
    snap = sysload.snapshot(gpu_query=lambda: None)
    assert snap["gpus"] == []
    assert 0 <= snap["cpu_pct"] <= 100
    assert 0 < snap["ram_used_gb"] <= snap["ram_total_gb"]


def test_system_route(tmp_path, monkeypatch):
    class Runner:
        def start(self): ...
        def stop(self, timeout=5.0): ...

    monkeypatch.setattr(sysload, "_nvidia_smi", lambda: "GPU X, 50, 1024, 2048, 40")
    settings = Settings(data_dir=str(tmp_path))
    app = create_app(settings, runner=Runner(), store=Store(tmp_path / "t.db"))
    with TestClient(app) as c:
        body = c.get("/api/system").json()
    assert body["gpus"] == [{"name": "GPU X", "util_pct": 50.0, "mem_used_gb": 1.0, "mem_total_gb": 2.0, "temp_c": 40.0}]
    assert {"cpu_pct", "ram_used_gb", "ram_total_gb"} <= body.keys()
