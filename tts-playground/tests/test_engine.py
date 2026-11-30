import pytest

from client import WorkerClient
from engine import WorkerEngine

from test_client import fake_cmd


def make_engine(tmp_path, *flags):
    client = WorkerClient(fake_cmd(*flags), tmp_path / "w.log")
    client.load("m")
    engine = WorkerEngine(client)
    engine.configure("", "", 0, 32)
    return engine


@pytest.fixture
def engine(tmp_path):
    e = make_engine(tmp_path)
    yield e
    e._client.close()


@pytest.fixture
def engine_fail_on_boom(tmp_path):
    e = make_engine(tmp_path, "--fail-on", "boom")
    yield e
    e._client.close()


def test_synthesize_queues_chunks_and_records_timing(engine):
    assert engine.synthesize("ক।") is True
    assert engine.queue.qsize() == 3
    t = engine.timings_log[0]
    assert t.text == "ক।" and t.first_chunk is not None and t.audio_s == pytest.approx(0.3)
    assert t.error is None and t.start <= t.first_chunk <= t.end


def test_error_sentence_returns_false(engine_fail_on_boom):
    assert engine_fail_on_boom.synthesize("boom") is False
    assert "boom" in engine_fail_on_boom.errors[0]
    assert engine_fail_on_boom.timings_log[0].error


def test_stop_keeps_worker_in_sync(engine):
    engine.stop()
    engine.synthesize("ক")
    assert engine.queue.qsize() == 0
    engine.reset()
    assert engine.synthesize("খ") is True and engine.queue.qsize() == 3


def test_stream_info(engine):
    assert engine.get_stream_info()[1:] == (1, 16000)
    assert engine.engine_name == "tts-playground-worker"
    assert engine.get_voices() == []
