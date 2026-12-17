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
    kw.setdefault("pid_alive", lambda pid: False)   # never look at real pids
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


def test_unknown_server_on_the_port_is_an_error(fish_dir):
    procs = []
    c = client(fish_dir, Server(), procs, pid_alive=lambda pid: False)
    with pytest.raises(WorkerError, match="port 8097 is in use by another fish server; stop it"):
        c.load()
    assert procs == [] and not c.alive()


def state_client(fish_dir, server, procs, alive, killed, **kw):
    """A client whose recorded pids live while in alive; kill(pid, sig) records the call and ends the pid."""
    def kill(pid, sig):
        killed.append((pid, sig)); alive.discard(pid)
    return client(fish_dir, server, procs, pid_alive=lambda pid: pid in alive, kill=kill, **kw)


def test_load_writes_the_state_file_and_close_removes_it(fish_dir, monkeypatch):
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    monkeypatch.setattr("voicebot.bn.fish_tts.os.killpg", lambda pid, sig: None, raising=False)
    procs = []
    c = state_client(fish_dir, Server(up_after=1), procs, set(), [])
    c.load()
    state = c.state_path
    assert state == fish_dir[0] / "log.json"
    assert json.loads(state.read_text()) == {"pid": 4242, "checkpoint": str(fish_dir[1]), "port": 8097}
    c.close()
    assert not state.exists() and procs[0].returncode is not None


def test_reuses_only_a_recorded_server_for_the_same_checkpoint(fish_dir):
    procs, alive, killed = [], {777}, []
    c = state_client(fish_dir, Server(), procs, alive, killed)
    c.state_path.write_text(json.dumps({"pid": 777, "checkpoint": str(fish_dir[1]), "port": 8097}))
    assert c.load()["sample_rate"] == 44100 and c.alive() and procs == [] and killed == []
    c.close()                                     # an adopted server is ours: stopped, state file removed
    assert killed and killed[0][0] == 777 and not c.state_path.exists()


def test_recorded_server_with_a_dead_pid_is_not_reused(fish_dir):
    c = state_client(fish_dir, Server(), [], set(), [])
    c.state_path.write_text(json.dumps({"pid": 777, "checkpoint": str(fish_dir[1]), "port": 8097}))
    with pytest.raises(WorkerError, match="in use by another fish server"):
        c.load()


def test_own_server_for_another_checkpoint_is_stopped_first(fish_dir, monkeypatch):
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    procs, alive, killed = [], {777}, []

    class Swap(Server):   # the old server answers until it is killed, the new one after one poll
        def __call__(self, request, timeout=None):
            if request.full_url.endswith("/v1/health") and not procs and 777 not in alive:
                raise urllib.error.URLError("refused")
            return super().__call__(request, timeout)

    c = state_client(fish_dir, Swap(), procs, alive, killed)
    c.state_path.write_text(json.dumps({"pid": 777, "checkpoint": "/elsewhere/r-old/export/fish-dir", "port": 8097}))
    c.load()
    assert [pid for pid, _ in killed] == [777] and len(procs) == 1
    assert json.loads(c.state_path.read_text())["checkpoint"] == str(fish_dir[1])
    assert json.loads(c.state_path.read_text())["pid"] == 4242


def test_close_keeps_a_state_file_another_client_rewrote(fish_dir, monkeypatch):
    monkeypatch.setattr("voicebot.bn.fish_tts.time.sleep", lambda s: None)
    monkeypatch.setattr("voicebot.bn.fish_tts.os.killpg", lambda pid, sig: None, raising=False)
    c = state_client(fish_dir, Server(up_after=1), [], set(), [])
    c.load()
    c.state_path.write_text(json.dumps({"pid": 9999, "checkpoint": "other", "port": 8097}))
    c.close()
    assert json.loads(c.state_path.read_text())["pid"] == 9999


def test_fish_dir_run_stream_uses_the_export_dir(tmp_path, monkeypatch):
    from voicebot.bn import tts_worker
    export = tmp_path / "r-f1500001" / "export" / "fish-dir"
    export.mkdir(parents=True)
    entry = Entry(slug="r-f1500001", kind="tts", role=None, engine="fish", model=str(export), device="cuda",
                  family="fish", options={"run": "r-f1500001", "server_dir": "/srv/fish", "port": 8099,
                                          "refs_dir": [str(export / "refs")]})
    got = {}
    monkeypatch.setattr(tts_worker, "make_worker_stream", lambda e, s, spawn: got.setdefault("c", spawn("fish")))
    c = make_fish_stream(entry, Settings.load(env={}))
    cmd = c.command()
    assert cmd[cmd.index("--llama-checkpoint-path") + 1] == str(export)
    assert cmd[cmd.index("--decoder-checkpoint-path") + 1] == str(export / "codec.pth")
    assert "127.0.0.1:8099" in cmd and c.state_path == tts_worker.LOGS / "tts-fish-server.json"


def test_fish_run_refs_own_clips_then_long_voices(tmp_path):
    export = tmp_path / "r-f1500001" / "export" / "fish-dir"
    long_dir, own = tmp_path / "long", export / "refs"
    for d, name, text in ((own, "Sonya", "আমি সোনিয়া।"), (long_dir, "Farhan_long1", "আমি ফারহান।")):
        d.mkdir(parents=True)
        (d / f"{name}.wav").write_bytes(b"RIFF")
        (d / f"{name}.txt").write_text(text, encoding="utf-8")
    entry = Entry(slug="r-f1500001", kind="tts", role=None, engine="fish", model=str(export), device="cuda",
                  family="fish", options={"run": "r-f1500001", "dataset": "ds1",
                                          "refs_dir": [str(own), str(tmp_path / "missing"), str(long_dir)]})
    refs = list_refs(entry, [])
    wavs = [r["wav"] for r in refs if r["wav"]]
    assert wavs == [str(own / "Sonya.wav"), str(long_dir / "Farhan_long1.wav")]   # no duplicate of the run's clip
    assert refs[0]["label"].startswith("Run voice · Sonya") and refs[1]["label"].startswith("Long voice · Farhan")
    assert refs[2]["id"] == "builtin"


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


def test_synth_streams_pcm_with_reference_and_seed(fish_dir, tmp_path):
    ref = tmp_path / "Sonya.wav"
    ref.write_bytes(b"RIFFsonya")
    server = Server(up_after=1, tts=(PCM + b"\x07",))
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
    c = client(fish_dir, Server(up_after=1, tts=(header + PCM,)))
    c.load()
    assert b"".join(p for k, p in c.synth({"text": "এক"}) if k == "A") == PCM


def test_no_reference_and_errors(fish_dir):
    server = Server(up_after=1, tts=(urllib.error.HTTPError("u", 500, "e", {}, io.BytesIO(b"Failed to generate speech")), b""))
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
    server = Server(up_after=1)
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
