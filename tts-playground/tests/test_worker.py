import io

import pytest

from protocol import read_frame, write_json
from fake_worker import FakeHandler

LOAD = {"op": "load", "ckpt": "x", "device": "cpu"}
QUIT = {"op": "quit"}


def synth(i, text):
    return {"op": "synth", "id": i, "text": text, "ref_wav": "r.wav", "ref_text": "খ",
            "seed": 0, "nfe_step": 32}


def run_serve(msgs, handler=None):
    from worker import serve
    inp = io.BytesIO()
    for m in msgs:
        write_json(inp, m)
    inp.seek(0)
    out = io.BytesIO()
    serve(handler or FakeHandler(), inp, out)
    out.seek(0)
    frames = []
    while (f := read_frame(out)) is not None:
        frames.append(f)
    return frames


def test_serve_load_synth_done():
    frames = run_serve([LOAD, synth(1, "ক"), QUIT])
    assert frames[0][1]["ev"] == "loaded" and frames[0][1]["sample_rate"] == 16000
    assert "load_s" in frames[0][1]
    assert [k for k, _ in frames[1:4]] == ["A", "A", "A"]
    done = frames[4][1]
    assert done["ev"] == "done" and done["id"] == 1 and done["audio_s"] == pytest.approx(0.3)
    assert "synth_s" in done
    assert len(frames) == 5


def test_serve_error_keeps_running():
    frames = run_serve([LOAD, synth(1, "boom"), synth(2, "ok"), QUIT], handler=FakeHandler(fail_on="boom"))
    errs = [f for k, f in frames if k == "J" and f.get("ev") == "error"]
    assert errs[0]["id"] == 1 and "boom" in errs[0]["message"] and errs[0]["trace"]
    last = frames[-1][1]
    assert last["ev"] == "done" and last["id"] == 2 and "synth_s" in last and "audio_s" in last


def test_serve_returns_on_eof():
    frames = run_serve([LOAD])
    assert [f["ev"] for _, f in frames] == ["loaded"]


def test_serve_unknown_op_is_error():
    frames = run_serve([{"op": "nope"}, QUIT])
    assert frames[0][1]["ev"] == "error"


def test_main_rejects_unknown_family():
    from worker import main

    with pytest.raises(SystemExit) as exc:
        main(["nope"])
    assert str(exc.value) == "usage: worker.py f5|cosyvoice|chatterbox"


def test_main_keeps_fd1_out_of_the_frame_stream():
    import subprocess
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent.parent
    code = (
        "import os, sys, worker\n"
        "from protocol import write_json\n"
        "def fake_serve(handler, inp, out):\n"
        "    os.write(1, b'native junk on fd 1\\n')\n"
        "    print('python print')\n"
        "    write_json(out, {'ev': 'ok'})\n"
        "worker.serve = fake_serve\n"
        "worker.main(['f5'])\n")
    proc = subprocess.run([sys.executable, "-c", code], cwd=here, input=b"", capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    frame = read_frame(io.BytesIO(proc.stdout))
    assert frame == ("J", {"ev": "ok"}) and proc.stdout.count(b"junk") == 0
    assert b"native junk" in proc.stderr and b"python print" in proc.stderr


def test_serve_passes_fast_only_when_the_request_has_it():
    handler = FakeHandler()
    run_serve([LOAD, synth(1, "ক"), QUIT], handler)
    assert handler.last_opts == {}
    run_serve([LOAD, {**synth(2, "ক"), "fast": False}, QUIT], handler)
    assert handler.last_opts == {"fast": False}
