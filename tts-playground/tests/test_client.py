import sys
import threading
from pathlib import Path

import pytest

from client import WorkerClient, WorkerError, worker_command


def fake_cmd(*args):
    return [sys.executable, "tests/fake_worker.py", *args]


def req(i, text):
    return {"op": "synth", "id": i, "text": text, "ref_wav": "", "ref_text": "", "seed": 0,
            "nfe_step": 32}


@pytest.fixture
def tmp_log(tmp_path):
    return tmp_path / "worker.log"


def test_load_and_synth_stream(tmp_log):
    c = WorkerClient(fake_cmd(), tmp_log)
    try:
        info = c.load("x")
        frames = list(c.synth(req(1, "ক")))
    finally:
        c.close()
    assert info["sample_rate"] == 16000 and c.sample_rate == 16000
    assert [k for k, _ in frames] == ["A", "A", "A", "J"] and frames[-1][1]["ev"] == "done"


def test_synth_error_frame_then_reusable(tmp_log):
    c = WorkerClient(fake_cmd("--fail-on", "bad"), tmp_log)
    try:
        c.load("m")
        frames = list(c.synth(req(1, "bad")))
        assert [k for k, _ in frames] == ["J"] and frames[0][1]["ev"] == "error"
        assert c.alive()
        assert list(c.synth(req(2, "ok")))[-1][1]["ev"] == "done"
    finally:
        c.close()


def test_worker_crash_mid_synth(tmp_log):
    c = WorkerClient(fake_cmd("--crash-on", "x"), tmp_log)
    c.load("m")
    with pytest.raises(WorkerError):
        list(c.synth(req(1, "x")))
    assert not c.alive()


def test_synth_timeout_kills_worker(tmp_log):
    c = WorkerClient(fake_cmd("--hang-on", "x"), tmp_log, timeout_s=1)
    c.load("m")
    with pytest.raises(WorkerError, match="no audio for 1"):
        list(c.synth(req(1, "x")))
    assert not c.alive()


def test_close_stops_process(tmp_log):
    c = WorkerClient(fake_cmd(), tmp_log)
    c.load("m")
    c.close()
    assert not c.alive()


def test_close_kills_hung_worker(tmp_log):
    c = WorkerClient(fake_cmd("--hang-on", "x"), tmp_log, timeout_s=60)
    c.load("m")
    errors = []

    def run():
        try:
            list(c.synth(req(1, "x")))
        except WorkerError as exc:
            errors.append(exc)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    c.close()
    t.join(15)
    assert not c.alive() and not t.is_alive() and errors


def test_abandoned_synth_does_not_leak_frames(tmp_log):
    c = WorkerClient(fake_cmd(), tmp_log)
    try:
        c.load("m")
        gen = c.synth(req(1, "a"))
        assert next(gen)[0] == "A"
        gen.close()
        frames = list(c.synth(req(2, "b")))
        assert [k for k, _ in frames] == ["A", "A", "A", "J"]
        assert frames[-1][1]["id"] == 2
    finally:
        c.close()


def test_load_right_after_timeout_kill(tmp_log):
    c = WorkerClient(fake_cmd("--hang-on", "x"), tmp_log, timeout_s=1)
    c.load("m")
    with pytest.raises(WorkerError):
        list(c.synth(req(1, "x")))
    try:
        assert c.load("m")["sample_rate"] == 16000
        assert list(c.synth(req(2, "ok")))[-1][1]["id"] == 2
    finally:
        c.close()


def test_worker_command_paths():
    assert worker_command("f5", Path("/r"))[:4] == [
        "uv", "run", "--frozen", "--project"]
    assert worker_command("f5", Path("/r"))[4] == str(Path("/r/backend/workers/backends/f5"))
    assert worker_command("f5", Path("/r"))[5:] == [
        "python", str(Path("/r/tts-playground/worker.py")), "f5"]


def test_load_times_out_and_kills_worker(tmp_log):
    c = WorkerClient(fake_cmd("--hang-on-load"), tmp_log, load_timeout_s=0.5)
    with pytest.raises(WorkerError, match="no answer to load for 0.5 s"):
        c.load("x")
    assert not c.alive()
