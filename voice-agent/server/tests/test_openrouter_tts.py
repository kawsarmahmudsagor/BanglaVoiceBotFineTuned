"""OpenRouter cloud TTS (voicebot.bn.openrouter_tts): a fake urlopen stands in for the HTTP API."""
import base64
import io
import json
import urllib.error

import pytest

from voicebot.bn.openrouter_tts import OpenRouterClient, make_openrouter_stream
from voicebot.bn.playground import WorkerError
from voicebot.bn.tts_worker import list_refs, select_ref, take_sentence_timings
from voicebot.catalog import Entry, load_catalog
from voicebot.config import REPO_ROOT, Settings
from voicebot.tts import output_format

PCM = b"\x01\x00" * 4000
ENTRY = Entry(slug="fish-s3-pro-free", kind="tts", role=None, engine="openrouter", model="fish-audio/s3-pro:free",
              device="cpu", family="openrouter", label="Cloud · Fish")
SETTINGS = Settings.load(env={"OPENROUTER_API_KEY": "sk-test"})


class Resp(io.BytesIO):
    def __init__(self, data, ctype="audio/pcm"):
        super().__init__(data)
        self.headers = {"Content-Type": ctype}


class Opener:
    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        return Resp(r) if isinstance(r, bytes) else r

    def body(self, i=-1):
        return json.loads(self.requests[i].data.decode("utf-8"))


def http_error(code, msg="nope"):
    return urllib.error.HTTPError("u", code, "err", {}, io.BytesIO(json.dumps({"error": {"message": msg}}).encode()))


def client(opener, **kw):
    c = OpenRouterClient("fish-audio/s3-pro:free", "sk-test", opener=opener, retry_wait_s=0, **kw)
    c.load()
    return c


def test_catalog_lists_the_fish_entry():
    e = {x.slug: x for x in load_catalog(REPO_ROOT / "server" / "voicebot" / "catalog.toml")}["fish-s3-pro-free"]
    assert (e.engine, e.model, e.kind, e.family) == ("openrouter", "fish-audio/s3-pro:free", "tts", "openrouter")


def test_settings_read_the_key_and_defaults():
    s = Settings.load(env={})
    assert (s.openrouter_api_key, s.openrouter_tts_sample_rate, s.openrouter_tts_speed) == ("", 44100, 1.0)
    assert SETTINGS.openrouter_api_key == "sk-test"


def test_load_without_key_fails():
    with pytest.raises(WorkerError, match="OPENROUTER_API_KEY"):
        OpenRouterClient("m", "").load()


def test_synth_streams_pcm_and_sends_the_request():
    op = Opener(PCM + b"\x05")   # an odd trailing byte is dropped, never split mid-sample
    frames = list(client(op).synth({"text": "আমি ভাত খাই।"}))
    audio = b"".join(p for k, p in frames if k == "A")
    assert audio == PCM and all(len(p) % 2 == 0 for k, p in frames if k == "A")
    assert frames[-1][0] == "J" and frames[-1][1]["ev"] == "done"
    assert frames[-1][1]["audio_s"] == pytest.approx(len(PCM) / 2 / 44100)
    req = op.requests[0]
    assert req.full_url == "https://openrouter.ai/api/v1/audio/speech"
    assert req.get_header("Authorization") == "Bearer sk-test"
    assert op.body() == {"model": "fish-audio/s3-pro:free", "input": "আমি ভাত খাই।", "response_format": "pcm"}


def test_reference_clip_is_sent_for_cloning(tmp_path):
    wav = tmp_path / "Farhan.wav"
    wav.write_bytes(b"RIFFdata")
    op = Opener(PCM)
    list(client(op, voice="ignored-when-cloning", speed=1.2).synth(
        {"text": "হ্যালো", "ref_wav": str(wav), "ref_text": "আমি ফারহান।"}))
    body = op.body()
    assert body["speed"] == 1.2 and "voice" not in body
    audio_ref, text_ref = body["input_references"]
    assert audio_ref["input_audio"]["data"] == "data:audio/wav;base64," + base64.b64encode(b"RIFFdata").decode()
    assert text_ref == {"type": "text", "text": "আমি ফারহান।"}


def test_provider_sort_in_body_and_omitted_when_empty():
    op = Opener(PCM)
    list(client(op, provider_sort="throughput").synth({"text": "আমি।"}))
    assert op.body()["provider"] == {"sort": "throughput"}
    op = Opener(PCM)
    list(client(op).synth({"text": "আমি।"}))
    assert "provider" not in op.body()


def test_stream_factory_passes_the_settings_sort():
    from voicebot.bn.openrouter_tts import make_openrouter_stream  # noqa: F401
    import voicebot.bn.openrouter_tts as m
    seen = {}
    class C(m.OpenRouterClient):
        def __init__(self, *a, **kw): seen.update(kw); super().__init__(*a, **kw)
    orig, m.OpenRouterClient = m.OpenRouterClient, C
    try:
        entry = next(e for e in load_catalog(REPO_ROOT / "server" / "voicebot" / "catalog.toml") if e.engine == "openrouter" and e.kind == "tts")
        make_openrouter_stream(entry, SETTINGS)
    finally:
        m.OpenRouterClient = orig
    assert seen["provider_sort"] == "throughput"


def test_builtin_voice_sends_no_reference_but_the_voice_id():
    op = Opener(PCM)
    list(client(op, voice="abc123").synth({"text": "হ্যালো", "ref_wav": "", "ref_text": ""}))
    assert op.body()["voice"] == "abc123" and "input_references" not in op.body()


def test_rate_limit_is_retried_once_then_reported():
    op = Opener(http_error(429), PCM)
    frames = list(client(op).synth({"text": "এক"}))
    assert len(op.requests) == 2 and frames[-1][1]["ev"] == "done"
    op = Opener(http_error(429, "free tier limit"), http_error(429, "free tier limit"))
    frames = list(client(op).synth({"text": "এক"}))
    assert frames == [("J", {"ev": "error", "message": "OpenRouter TTS HTTP 429: free tier limit"})]


def test_bad_request_is_not_retried():
    op = Opener(http_error(400, "bad"))
    frames = list(client(op).synth({"text": "এক"}))
    assert len(op.requests) == 1 and "HTTP 400: bad" in frames[0][1]["message"]


def test_json_body_and_empty_audio_are_errors():
    assert list(client(Opener(Resp(b'{"error":1}', "application/json"))).synth({"text": "এক"}))[-1][1]["ev"] == "error"
    assert "no audio" in list(client(Opener(b"")).synth({"text": "এক"}))[-1][1]["message"]


def test_stream_speaks_bangla_and_skips_a_failed_sentence():
    op = Opener(http_error(400, "boom"), PCM)
    stream = make_openrouter_stream(ENTRY, SETTINGS, opener=op)
    assert output_format(stream) == {"sample_rate": 44100, "channels": 1, "encoding": "pcm_s16le"}
    assert stream.tts_ref == "builtin"                 # the provider's default voice first
    assert stream.engine.synthesize("প্রথম বাক্য।") is False   # a failed sentence is skipped, not a crash
    assert stream.engine.synthesize("দ্বিতীয় বাক্য ১২।") is True
    assert "১২" not in op.body()["input"] and "বারো" in op.body()["input"]   # bn_normalize ran
    assert stream.engine.take_crash() is None
    assert [t["error"] is None for t in take_sentence_timings(stream.engine)] == [False, True]


def test_refs_offer_the_default_voice_and_clips(tmp_path):
    refs = list_refs(ENTRY, [])
    assert refs[0]["id"] == "builtin" and refs[0]["kind"] == "clip"
    assert any(r["id"].startswith("docs:") for r in refs)   # the Bangla docs voice can be cloned


def test_selecting_a_run_clip_clones_it(tmp_path):
    export = tmp_path / "r-00000001" / "export" / "model"
    (export / "refs").mkdir(parents=True)
    (export / "refs" / "Sonya.wav").write_bytes(b"RIFFsonya")
    (export / "refs" / "Sonya.txt").write_text("আমি সোনিয়া।", encoding="utf-8")
    run = Entry(slug="r-00000001", kind="tts", role=None, engine="worker", model=str(export), device="cuda",
                family="f5", options={"run": "r-00000001", "refs_dir": str(export / "refs")})
    op = Opener(PCM)
    stream = make_openrouter_stream(ENTRY, SETTINGS, opener=op)
    rid = next(r["id"] for r in list_refs(ENTRY, [ENTRY, run]) if r["wav"] and r["wav"].endswith("Sonya.wav"))
    assert select_ref(stream, rid, [ENTRY, run])
    stream.engine.synthesize("শুভ সকাল।")
    refs = op.body()["input_references"]
    assert refs[0]["input_audio"]["data"].endswith(base64.b64encode(b"RIFFsonya").decode())
    assert refs[1]["text"] == "আমি সোনিয়া।"
    assert stream.greeting() is not None               # a cloned clip also greets on Start call
