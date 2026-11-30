import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from client import WorkerClient  # noqa: E402
from engine import WorkerEngine  # noqa: E402
from test_client import fake_cmd  # noqa: E402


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
