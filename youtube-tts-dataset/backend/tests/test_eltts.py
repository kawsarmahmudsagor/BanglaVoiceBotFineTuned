import json

import httpx
import pytest

from ytds.pipeline.eltts import (MAYBE_CHARGED, TtsMaybeCharged, CONTEXT_FIELD, CONTEXT_MAX, RETRY_WAITS, TtsClient, TtsFailed, TtsKeyRejected,
                                 TtsOutOfCredits)

KEY = "sk-secret-key-123"


def make(handler):
    sleeps: list[float] = []
    c = TtsClient(KEY, transport=httpx.MockTransport(handler), sleep=sleeps.append)
    return c, sleeps


def speak(c, **kw):
    return c.speak("হ্যালো", voice_id="VID", model_id="eleven_v3", seed=7, stability=0.5, **kw)


def test_voices_filters_and_orders():
    def h(req):
        assert req.url.path == "/v2/voices" and req.headers["xi-api-key"] == KEY
        return httpx.Response(200, json={"voices": [
            {"voice_id": "a", "name": "Zed", "category": "cloned"},
            {"voice_id": "b", "name": "Premade", "category": "premade"},
            {"voice_id": "c", "name": "Amy", "category": "generated",
             "verified_languages": [{"language": "bn"}]},
            {"voice_id": "d", "name": "Bob", "category": "cloned"}]})
    c, _ = make(h)
    v = c.voices()
    assert [x["id"] for x in v] == ["d", "a", "c"]
    assert v[2] == {"id": "c", "name": "Amy", "category": "generated", "languages": ["bn"]}


def test_subscription_remaining():
    def h(req):
        assert req.url.path == "/v1/user/subscription"
        return httpx.Response(200, json={"character_limit": 30018, "character_count": 71, "tier": "creator",
                                         "next_character_count_reset_unix": 1790000000})
    c, _ = make(h)
    assert c.subscription() == {"remaining": 29947, "limit": 30018, "used": 71, "reset_unix": 1790000000,
                                "tier": "creator"}


def test_speak_sends_body_and_reads_cost():
    seen = []

    def h(req):
        seen.append(req)
        hdr = {"character-cost": "42"} if len(seen) == 1 else {}
        return httpx.Response(200, content=b"PCM", headers=hdr)
    c, _ = make(h)
    r = speak(c, context="x" * (CONTEXT_MAX + 50))
    req = seen[0]
    assert req.url.path == "/v1/text-to-speech/VID" and req.url.params["output_format"] == "pcm_24000"
    assert req.headers["xi-api-key"] == KEY
    b = json.loads(req.content)
    assert b["model_id"] == "eleven_v3" and b["text"] == "হ্যালো" and b["language_code"] == "bn"
    assert b["seed"] == 7 and b["voice_settings"] == {"stability": 0.5, "similarity_boost": 0.75}
    assert b[CONTEXT_FIELD] == "x" * CONTEXT_MAX
    assert (r.audio, r.fmt, r.cost) == (b"PCM", "pcm_24000", 42)
    assert speak(c).cost == len("হ্যালো")
    assert CONTEXT_FIELD not in json.loads(seen[1].content)


def test_context_field_rejected_falls_back_once():
    bodies = []

    def h(req):
        b = json.loads(req.content)
        bodies.append(b)
        if CONTEXT_FIELD in b:
            return httpx.Response(422, json={"detail": {"message": f"{CONTEXT_FIELD} is not supported"}})
        return httpx.Response(200, content=b"A")
    c, _ = make(h)
    assert speak(c, context="before").audio == b"A"
    assert c.context_ok is False and len(bodies) == 2
    speak(c, context="before")
    assert CONTEXT_FIELD not in bodies[-1] and len(bodies) == 3


def test_pcm_refused_falls_back_to_mp3():
    fmts = []

    def h(req):
        fmts.append(req.url.params["output_format"])
        if fmts[-1] == "pcm_24000":
            return httpx.Response(403, json={"detail": {"message": "output_format pcm_24000 needs a higher tier"}})
        return httpx.Response(200, content=b"MP3")
    c, _ = make(h)
    r = speak(c)
    assert fmts == ["pcm_24000", "mp3_44100_128"] and r.fmt == c.fmt == "mp3_44100_128"


@pytest.mark.parametrize("status,body", [(402, {"detail": {"message": "no credits"}}),
                                         (401, {"detail": {"status": "quota_exceeded", "message": "x"}})])
def test_out_of_credits(status, body):
    c, _ = make(lambda req: httpx.Response(status, json=body))
    with pytest.raises(TtsOutOfCredits):
        speak(c)


def test_key_rejected():
    c, _ = make(lambda req: httpx.Response(401, json={"detail": {"status": "invalid_api_key", "message": "bad"}}))
    with pytest.raises(TtsKeyRejected):
        speak(c)


@pytest.mark.parametrize("fail", [lambda req: httpx.Response(429), lambda req: httpx.Response(500),
                                  httpx.ConnectError("boom")])
def test_retries_then_fails(fail):
    def h(req):
        if isinstance(fail, Exception):
            raise fail
        return fail(req)
    c, sleeps = make(h)
    with pytest.raises(TtsFailed):
        speak(c)
    assert sleeps == list(RETRY_WAITS) == [1, 2, 4, 8]


def test_unprocessable_text():
    c, sleeps = make(lambda req: httpx.Response(422, json={"detail": {"message": "text is too short"}}))
    with pytest.raises(TtsFailed, match="text is too short"):
        speak(c)
    assert sleeps == []


def test_key_never_in_errors():
    for h in (lambda req: httpx.Response(422, json={"detail": {"message": f"bad key {KEY}"}}),
              lambda req: httpx.Response(401, json={"detail": {"message": f"key {KEY}"}}),
              lambda req: httpx.Response(402, json={"detail": {"message": f"key {KEY}"}}),
              lambda req: httpx.Response(500, text=KEY)):
        c, _ = make(h)
        with pytest.raises(Exception) as ei:
            speak(c)
        assert KEY not in str(ei.value)


def test_close_closes_http_client():
    c, _ = make(lambda req: httpx.Response(200, json={}))
    c.close()
    assert c._http.is_closed


def test_speak_retries_connect_timeout():
    calls = []

    def h(req):
        calls.append(1)
        if len(calls) < 3:
            raise httpx.ConnectTimeout("slow")
        return httpx.Response(200, content=b"\0\0", headers={"character-cost": "5"})
    c, sleeps = make(h)
    assert speak(c).cost == 5 and sleeps == [1, 2]


@pytest.mark.parametrize("err", [httpx.ReadTimeout("late"), httpx.RemoteProtocolError("closed"),
                                 httpx.WriteError("half sent")])
def test_speak_does_not_retry_once_the_request_was_sent(err):
    calls = []

    def h(req):
        calls.append(1)
        raise err
    c, sleeps = make(h)
    with pytest.raises(TtsMaybeCharged) as e:
        speak(c)
    assert isinstance(e.value, TtsFailed) and len(calls) == 1 and sleeps == []
    assert str(e.value) == MAYBE_CHARGED == "Request timed out after sending; ElevenLabs may have charged for it."
    assert KEY not in str(e.value)


def test_get_requests_retry_read_timeouts():
    calls = []

    def h(req):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("late")
        return httpx.Response(200, json={"character_limit": 10, "character_count": 1})
    c, sleeps = make(h)
    assert c.subscription()["remaining"] == 9 and sleeps == [1]
