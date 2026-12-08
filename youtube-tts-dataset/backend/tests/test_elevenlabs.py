"""ElevenLabs Scribe client: key rotation, retries, request shape (spec 2026-12-03 ElevenLabs §4.1-4.2)."""
import json

import httpx
import pytest

from ytds.pipeline.elevenlabs import ElevenLabsClient, ElevenLabsExhausted, ElevenLabsFailed

WORDS = [{"type": "word", "text": "আমি", "start": 0.1, "end": 0.4},
         {"type": "spacing", "text": " ", "start": 0.4, "end": 0.5},
         {"type": "word", "text": "যাই।", "start": 0.5, "end": 0.9}]
OK = {"language_code": "ben", "text": "আমি যাই।", "words": WORDS}


def _client(script, keys=("k1", "k2", "k3")):
    """script: key -> list of (status, json body); the last entry repeats. Returns (client, seen keys)."""
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        key = req.headers["xi-api-key"]
        seen.append(key)
        steps = script[key]
        status, body = steps.pop(0) if len(steps) > 1 else steps[0]
        return httpx.Response(status, json=body)

    return ElevenLabsClient(list(keys), transport=httpx.MockTransport(handler), sleep=lambda s: None), seen


def _words(r):
    return [w["text"] for w in r]


def test_rotates_on_402():
    c, seen = _client({"k1": [(402, {"detail": {"status": "insufficient_credits"}})], "k2": [(200, OK)]})
    assert _words(c.transcribe(b"flac")) == ["আমি", "যাই।"]
    assert c.status()["exhausted"] == 1
    seen.clear()
    c.transcribe(b"flac")
    assert seen == ["k2"]


def test_401_quota_is_exhausted():
    c, _ = _client({"k1": [(401, {"detail": {"code": "quota_exceeded", "message": "This request exceeds your quota"}})],
                    "k2": [(200, OK)]})
    c.transcribe(b"flac")
    assert (c.status()["exhausted"], c.status()["dead"]) == (1, 0)


def test_401_invalid_is_dead():
    c, seen = _client({"k1": [(401, {"detail": {"code": "invalid_api_key", "message": "Invalid API key"}})],
                       "k2": [(200, OK)]})
    c.transcribe(b"flac")
    assert (c.status()["exhausted"], c.status()["dead"]) == (0, 1)
    assert seen == ["k1", "k2"]


def test_429_retried_same_key():
    c, seen = _client({"k1": [(429, {}), (429, {}), (200, OK)]})
    c.transcribe(b"flac")
    assert seen == ["k1", "k1", "k1"]


def test_5xx_persistent_fails():
    c, seen = _client({"k1": [(500, {"detail": "boom"})]})
    with pytest.raises(ElevenLabsFailed):
        c.transcribe(b"flac")
    assert len(seen) == 4
    assert c.status()["exhausted"] == 0 and c.available


def test_all_exhausted_raises():
    c, seen = _client({k: [(402, {})] for k in ("k1", "k2", "k3")})
    with pytest.raises(ElevenLabsExhausted):
        c.transcribe(b"flac")
    assert not c.available
    assert c.status() == {"keys": 3, "exhausted": 3, "dead": 0, "model": "scribe_v3"}
    seen.clear()
    with pytest.raises(ElevenLabsExhausted):
        c.transcribe(b"flac")
    assert seen == []


def test_request_fields():
    got = {}

    def handler(req: httpx.Request) -> httpx.Response:
        got["url"] = str(req.url)
        got["key"] = req.headers["xi-api-key"]
        got["body"] = req.read()
        return httpx.Response(200, json=OK)

    c = ElevenLabsClient(["k1"], transport=httpx.MockTransport(handler), sleep=lambda s: None)
    c.transcribe(b"FLACDATA")
    assert got["url"] == "https://api.elevenlabs.io/v1/speech-to-text"
    assert got["key"] == "k1"
    body = got["body"].decode("latin-1")
    for name, value in (("model_id", "scribe_v3"), ("language_code", "ben"), ("timestamps_granularity", "word"),
                        ("tag_audio_events", "false"), ("diarize", "false")):
        assert f'name="{name}"\r\n\r\n{value}\r\n' in body
    assert 'name="file"' in body and "FLACDATA" in body


def test_key_never_in_error_text():
    secret = "sk_SECRET123"
    c, _ = _client({secret: [(400, {"detail": {"message": "bad audio", "key": secret}})]}, keys=(secret,))
    with pytest.raises(ElevenLabsFailed) as e:
        c.transcribe(b"flac")
    assert secret not in str(e.value)
    assert "bad audio" in str(e.value)
    assert secret not in json.dumps(c.status())


# chunking and word mapping (§4.3)
from ytds.pipeline.elevenlabs import assign_words, plan_chunks, transcribe_pieces_el  # noqa: E402


def _pieces(spans, range_idx=0, start_idx=0):
    return [{"idx": start_idx + i, "range_idx": range_idx, "start_s": s, "end_s": e} for i, (s, e) in enumerate(spans)]


def test_plan_chunks_limit_and_late_gap():
    spans, t = [], 0.0
    for k in range(40):
        spans.append((t, t + 9.0))
        t += 9.0 + (2.0 if k == 28 else 0.3)  # piece 28 ends at 269.4 s; a 2 s gap follows it
    chunks = plan_chunks(_pieces(spans))
    assert chunks[0][-1]["idx"] == 28
    assert [p["idx"] for c in chunks for p in c] == list(range(40))
    assert all(c[-1]["end_s"] - c[0]["start_s"] <= 300.0 for c in chunks)


def test_plan_chunks_never_mixes_ranges():
    chunks = plan_chunks(_pieces([(0, 5), (6, 10)], 0) + _pieces([(50, 55), (56, 60)], 1, 2))
    assert [[p["idx"] for p in c] for c in chunks] == [[0, 1], [2, 3]]


def test_assign_words_midpoint_and_gap():
    pieces = _pieces([(10.0, 14.0), (15.0, 19.0)])
    words = [{"text": "আমি", "start": 1.0, "end": 2.0},     # 11.5 s: piece 0
             {"text": "ফাঁকে", "start": 4.4, "end": 4.8},   # 14.6 s: in the gap, nearer piece 1
             {"text": "যাই।", "start": 6.0, "end": 7.0}]    # 16.5 s: piece 1
    assert assign_words(words, pieces, 10.0) == [
        [{"text": "আমি", "start": 11.0, "end": 12.0}],
        [{"text": "ফাঁকে", "start": 14.4, "end": 14.8}, {"text": "যাই।", "start": 16.0, "end": 17.0}]]


def test_assign_words_missing_times_take_previous():
    pieces = _pieces([(0.0, 5.0)])
    words = [{"text": "এক", "start": 1.0, "end": 2.0}, {"text": "দুই", "start": None, "end": None},
             {"text": "তিন"}]
    assert assign_words(words, pieces, 0.0) == [[{"text": "এক", "start": 1.0, "end": 2.0},
                                                 {"text": "দুই", "start": 2.0, "end": 2.0},
                                                 {"text": "তিন", "start": 2.0, "end": 2.0}]]


class _FakeClient:
    def __init__(self, results):
        self.results, self.calls = list(results), 0

    def transcribe(self, flac: bytes):
        self.calls += 1
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def _wav(tmp_path, seconds):
    import numpy as np
    import soundfile as sf

    p = tmp_path / "vocals.wav"
    sf.write(p, np.zeros(int(seconds * 16000), dtype="float32"), 16000)
    return p


def test_transcribe_pieces_el_failed_chunk_then_continue(tmp_path):
    pieces = _pieces([(0.5, 2.0)], 0) + _pieces([(3.0, 4.5)], 1, 1)
    client = _FakeClient([ElevenLabsFailed("x"), [{"text": "ঠিক।", "start": 0.3, "end": 0.8}]])
    prog = []
    out = transcribe_pieces_el(pieces, _wav(tmp_path, 5), client, lambda d, n: prog.append((d, n)))
    assert out[0] is None and out[1]["text"] == "ঠিক।"
    assert out[1]["words"] == [{"text": "ঠিক।", "start": 3.2, "end": 3.7}]  # chunk 2 audio starts at 2.9 s (0.1 s pad)
    assert client.calls == 2 and prog[-1] == (2, 2)


def test_transcribe_pieces_el_exhausted_stops_requests(tmp_path):
    pieces = _pieces([(0.5, 2.0)], 0) + _pieces([(3.0, 4.5)], 1, 1)
    client = _FakeClient([ElevenLabsExhausted("x")])
    out = transcribe_pieces_el(pieces, _wav(tmp_path, 5), client, lambda d, n: None)
    assert out == [None, None] and client.calls == 1


def test_transcribe_pieces_el_no_words_gives_empty(tmp_path):
    pieces = _pieces([(0.5, 2.0), (2.5, 4.0)])
    out = transcribe_pieces_el(pieces, _wav(tmp_path, 5), _FakeClient([[]]), lambda d, n: None)
    assert out == [{"text": "", "words": []}, {"text": "", "words": []}]


def test_chunk_log_line_names_chunk_and_key(tmp_path, caplog):
    import logging

    c, _ = _client({"k1": [(402, {})], "k2": [(200, OK)]}, keys=("k1", "k2"))
    pieces = _pieces([(0.5, 2.0)], 0) + _pieces([(3.0, 4.5)], 1, 1)
    with caplog.at_level(logging.INFO, logger="ytds"):
        transcribe_pieces_el(pieces, _wav(tmp_path, 5), c, lambda d, n: None)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ElevenLabs chunk")]
    assert lines == ["ElevenLabs chunk 1/2 done (key 2 of 2)", "ElevenLabs chunk 2/2 done (key 2 of 2)"]
    assert not any("k1" in r.getMessage() or "k2" in r.getMessage().split("(")[0] for r in caplog.records)


def test_client_uses_base_url():
    urls = []

    def handler(req: httpx.Request) -> httpx.Response:
        urls.append(str(req.url))
        return httpx.Response(200, json=OK)

    c = ElevenLabsClient(["k1"], transport=httpx.MockTransport(handler), sleep=lambda s: None,
                         base_url="http://fake")
    c.transcribe(b"flac")
    assert urls == ["http://fake/v1/speech-to-text"]
