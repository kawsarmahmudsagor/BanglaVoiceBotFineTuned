"""Fish Audio S2 Pro through fish-speech's API server (voicebot.bn.fish_tts): fake process and HTTP."""
import base64
import io
import json
import urllib.error

import pytest

from voicebot.bn.fish_tts import FishServerClient, make_fish_stream
from voicebot.bn.playground import WorkerError
from voicebot.bn.runs import load_entries
from voicebot.bn.tts_worker import list_refs
from voicebot.catalog import Entry, load_catalog
from voicebot.config import REPO_ROOT, Settings
from voicebot.tts import output_format

CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"
PCM = b"\x03\x00" * 3000


class Resp(io.BytesIO):
    status = 200
    def __enter__(self): return self
    def __exit__(self, *a): return False


class Server:
    """Fake fish-speech server: /v1/health after up_after polls, /v1/tts answers from tts_bodies."""
    def __init__(self, up_after=0, tts=(PCM,)):
        self.polls, self.up_after, self.tts, self.requests = 0, up_after, list(tts), []

    def __call__(self, request, timeout=None):
        if request.full_url.endswith("/v1/health"):
            self.polls += 1
            if self.polls <= self.up_after:
                raise urllib.error.URLError("refused")
            return Resp(b'{"status":"ok"}')
        self.requests.append(request)
        r = self.tts.pop(0) if len(self.tts) > 1 else self.tts[0]
        if isinstance(r, Exception):
            raise r
        return Resp(r)

    def body(self, i=-1):
        return json.loads(self.requests[i].data.decode())


class Proc:
    def __init__(self, *a, **kw):
        self.args, self.kw, self.pid, self.returncode, self.waited = a, kw, 4242, None, False
    def poll(self): return self.returncode
    def wait(self, timeout=None): self.returncode = 0; self.waited = True
    def terminate(self): self.returncode = -15
    def kill(self): self.returncode = -9


@pytest.fixture
def fish_dir(tmp_path):
    srv = tmp_path / "fish-speech"
    (srv / "tools").mkdir(parents=True)
    (srv / "tools" / "api_server.py").write_text("")
    ckpt = srv / "checkpoints" / "s2-pro"
    ckpt.mkdir(parents=True)
    (ckpt / "codec.pth").write_bytes(b"x")
    return srv, ckpt


def client(fish_dir, server, procs=None, **kw):
    srv, ckpt = fish_dir
    procs = procs if procs is not None else []
    def popen(*a, **k):
        p = Proc(*a, **k); procs.append(p); return p
    return FishServerClient(str(srv), str(ckpt), srv / "log.txt", opener=server, popen=popen, **kw)


def test_load_starts_the_server_and_waits_for_health(fish_dir, monkeypatch):
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    procs, server = [], Server(up_after=3)
    c = client(fish_dir, server, procs)
    assert c.load()["sample_rate"] == 44100 and c.alive()
    cmd = procs[0].args[0]
    assert cmd[1:3] == ["tools/api_server.py", "--listen"] and "127.0.0.1:8097" in cmd
    assert cmd[-1].endswith("codec.pth") and procs[0].kw["start_new_session"] is True
    assert procs[0].kw["cwd"] == str(fish_dir[0])


def test_running_server_is_used_and_never_stopped(fish_dir):
    procs = []
    c = client(fish_dir, Server(), procs)
    c.load()
    assert procs == [] and c.alive()
    c.close()
    assert not c.alive()


def test_load_fails_clearly(fish_dir, tmp_path, monkeypatch):
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    missing = FishServerClient(str(tmp_path / "nope"), "x", tmp_path / "l", opener=Server(up_after=99))
    with pytest.raises(WorkerError, match="fish-speech not found"):
        missing.load()
    procs = []
    c = client(fish_dir, Server(up_after=99), procs)
    procs_died = procs
    def popen(*a, **k):
        p = Proc(*a, **k); p.returncode = 1; procs_died.append(p); return p
    c._popen = popen
    with pytest.raises(WorkerError, match="exited during startup"):
        c.load()


def test_a_startup_out_of_memory_fails_fast_and_stops_the_server(fish_dir, monkeypatch):
    # The server's model worker thread dies on the OOM but the process stays up and never answers /v1/health.
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    log = fish_dir[0] / "log.txt"
    log.write_text("torch.OutOfMemoryError: an earlier run\n")   # an earlier run's failure is not this one's
    procs = []
    c = client(fish_dir, Server(up_after=10**6), procs, start_timeout_s=2)
    polls = {"n": 0}
    real = c._healthy
    def healthy():
        polls["n"] += 1
        if polls["n"] == 3:
            with open(log, "a") as f:
                f.write("Traceback (most recent call last):\n"
                        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB\n")
        return real()
    c._healthy = healthy
    monkeypatch.setattr("voicebot.bn.fish_tts.os.killpg", lambda pid, sig: procs[0].terminate())
    with pytest.raises(WorkerError, match="ran out of GPU memory"):
        c.load()
    assert polls["n"] < 10 and procs[0].returncode is not None and not c.alive()


def test_a_recoverable_out_of_memory_line_does_not_stop_the_start(fish_dir, monkeypatch):
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    log = fish_dir[0] / "log.txt"
    procs = []
    c = client(fish_dir, Server(up_after=3), procs)
    real = c._healthy
    def healthy():
        with open(log, "a") as f:
            f.write("autotune: CUDA out of memory for one config, skipping\n")
        return real()
    c._healthy = healthy
    assert c.load()["sample_rate"] == 44100 and c.alive()


def test_synth_streams_pcm_with_reference_and_seed(fish_dir, tmp_path):
    ref = tmp_path / "Sonya.wav"
    ref.write_bytes(b"RIFFsonya")
    server = Server(tts=(PCM + b"\x07",))
    c = client(fish_dir, server)
    c.load()
    frames = list(c.synth({"text": "শুভ সকাল।", "ref_wav": str(ref), "ref_text": "আমি সোনিয়া।", "seed": 0}))
    assert b"".join(p for k, p in frames if k == "A") == PCM
    assert frames[-1][1]["ev"] == "done" and frames[-1][1]["audio_s"] == pytest.approx(len(PCM) / 2 / 44100)
    body = server.body()
    assert body["text"] == "শুভ সকাল।" and body["streaming"] is True and body["format"] == "wav"
    assert body["seed"] == 0 and body["normalize"] is False and body["use_memory_cache"] == "on"
    assert body["references"] == [{"audio": base64.b64encode(b"RIFFsonya").decode(), "text": "আমি সোনিয়া।"}]


def test_a_wav_header_is_stripped(fish_dir):
    header = b"RIFF" + b"\x00" * 40
    c = client(fish_dir, Server(tts=(header + PCM,)))
    c.load()
    assert b"".join(p for k, p in c.synth({"text": "এক"}) if k == "A") == PCM


def test_no_reference_and_errors(fish_dir):
    server = Server(tts=(urllib.error.HTTPError("u", 500, "e", {}, io.BytesIO(b"Failed to generate speech")), b""))
    c = client(fish_dir, server)
    c.load()
    first = list(c.synth({"text": "এক", "ref_wav": ""}))
    assert "references" not in server.body() and "HTTP 500: Failed to generate speech" in first[0][1]["message"]
    assert "no audio" in list(c.synth({"text": "দুই"}))[-1][1]["message"]


def test_stream_with_long_refs_first(fish_dir, tmp_path):
    long_dir = tmp_path / "long"
    long_dir.mkdir()
    (long_dir / "Farhan_long1.wav").write_bytes(b"RIFF")
    (long_dir / "Farhan_long1.txt").write_text("আমি ফারহান।", encoding="utf-8")
    srv, ckpt = fish_dir
    entry = Entry(slug="fish-s2-pro", kind="tts", role=None, engine="fish", model=str(ckpt), device="cuda",
                  family="fish", options={"server_dir": str(srv), "refs_dir": str(long_dir)})
    refs = list_refs(entry, [])
    assert refs[0]["label"].startswith("Long voice · Farhan_long1") and refs[1]["id"] == "builtin"
    server = Server()
    stream = make_fish_stream(entry, Settings.load(env={}), client=client(fish_dir, server))
    assert output_format(stream) == {"sample_rate": 44100, "channels": 1, "encoding": "pcm_s16le"}
    assert stream.tts_ref == str(long_dir / "Farhan_long1.wav")       # the first long voice is the default
    assert stream.engine.synthesize("শুভ সকাল ৫।") is True
    assert "পাঁচ" in server.body()["text"]                              # bn_normalize ran
    assert stream.greeting() is not None


def test_catalog_entry_only_where_the_weights_exist(tmp_path):
    e = {x.slug: x for x in load_catalog(CATALOG)}["fish-s2-pro"]
    assert (e.engine, e.family, e.options["port"]) == ("fish", "fish", 8097)
    listed = {x.slug for x in load_entries(CATALOG, tmp_path / "no-runs")}
    import pathlib
    assert ("fish-s2-pro" in listed) == pathlib.Path(e.model).is_dir()
