import httpx
import numpy as np
import pytest
from starlette.testclient import TestClient

from ytds.devtools import fake_elevenlabs as fake
from ytds.pipeline.elevenlabs import ElevenLabsClient
from ytds.pipeline.eltts import TtsClient, TtsFailed, TtsOutOfCredits

BASE = "http://testserver"


class _AppTransport(httpx.BaseTransport):
    """Sync httpx transport that forwards requests to the app through starlette's TestClient (TestClient's own
    _transport returns an async stream, which a plain httpx.Client rejects)."""

    def __init__(self, tc: TestClient):
        self._tc = tc

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        r = self._tc.request(request.method, str(request.url), headers=dict(request.headers),
                             content=request.read())
        return httpx.Response(r.status_code, headers=r.headers, content=r.content)


def _flac(pcm_bytes: bytes) -> bytes:
    import io
    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.frombuffer(pcm_bytes, dtype="<i2"), 24000, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


@pytest.fixture
def transport(monkeypatch):
    monkeypatch.delenv("FAKE_EL_CREDITS", raising=False)
    fake.reset()
    with TestClient(fake.app) as tc:
        yield _AppTransport(tc)


def test_fake_server_end_to_end_with_clients(transport, monkeypatch):
    tts = TtsClient("k", base_url=BASE, transport=transport, sleep=lambda s: None)
    voices = tts.voices()
    assert [v["id"] for v in voices] == ["fake_lina"]  # cloned only, as the real client filters
    assert voices[0]["name"] == "Lina_ATN_news (fake)"

    text = "a" * 20
    r = tts.speak(text, voice_id="fake_lina", model_id="eleven_v3", seed=1, stability=0.5, context="before")
    assert r.fmt == "pcm_24000" and r.cost == 20
    pcm = np.frombuffer(r.audio, dtype="<i2")
    assert len(pcm) == pytest.approx(24000 * max(0.5, 0.07 * 20), abs=2)
    assert np.abs(pcm).max() > 1000
    sub = tts.subscription()
    assert (sub["limit"], sub["used"], sub["remaining"]) == (30018, 20, 30018 - 20)

    words = ElevenLabsClient(["k"], transport=transport, base_url=BASE).transcribe(_flac(r.audio))
    assert " ".join(w["text"] for w in words) == text
    assert all(w["type"] == "word" and w["end"] >= w["start"] for w in words)

    short = tts.speak("hi", voice_id="fake_lina", model_id="eleven_v3", seed=1, stability=0.5)
    assert len(short.audio) // 2 == 12000  # 0.5 s floor

    monkeypatch.setenv("FAKE_EL_CREDITS", "25")
    with pytest.raises(TtsOutOfCredits):
        tts.speak("b" * 10, voice_id="fake_lina", model_id="eleven_v3", seed=1, stability=0.5)
    # raised at runtime without a restart
    monkeypatch.setenv("FAKE_EL_CREDITS", "1000")
    assert tts.speak("b" * 10, voice_id="fake_lina", model_id="eleven_v3", seed=1, stability=0.5).cost == 10


def test_each_clip_gets_its_own_words_after_resampling_and_reverse_order(transport):
    import io
    import soundfile as sf
    from scipy.signal import resample_poly

    tts = TtsClient("k", base_url=BASE, transport=transport, sleep=lambda s: None)
    texts = ["first line of words", "second different sentence here now"]
    flacs = []
    for text in texts:
        pcm = np.frombuffer(tts.speak(text, voice_id="fake_lina", model_id="eleven_v3", seed=1,
                                      stability=0.5).audio, dtype="<i2").astype("float32") / 32768
        buf = io.BytesIO()
        sf.write(buf, resample_poly(pcm[2400:-2400], 2, 3), 16000, format="FLAC")  # trimmed, 16 kHz
        flacs.append(buf.getvalue())
    scribe = ElevenLabsClient(["k"], transport=transport, base_url=BASE)
    for text, flac in reversed(list(zip(texts, flacs))):
        words = scribe.transcribe(flac)
        assert " ".join(w["text"] for w in words) == text


def test_fail_text_gives_500_and_admin_credits_route(transport):
    waits = []
    tts = TtsClient("k", base_url=BASE, transport=transport, sleep=waits.append)
    with pytest.raises(TtsFailed):
        tts.speak("this will FAIL", voice_id="fake_lina", model_id="eleven_v3", seed=1, stability=0.5)
    assert waits == [1.0, 2.0, 4.0, 8.0]
    http = TestClient(fake.app)
    assert http.post("/fake/credits", json={"credits": 5}).status_code == 200
    with pytest.raises(TtsOutOfCredits):
        tts.speak("too long", voice_id="fake_lina", model_id="eleven_v3", seed=1, stability=0.5)
