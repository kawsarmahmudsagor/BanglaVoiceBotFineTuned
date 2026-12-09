from pathlib import Path

import pytest

from ytds.config import REPO_ROOT
from ytds.pipeline.sheet import SheetError
from ytds.pipeline.transcript import parse_transcript


def _w(tmp_path, data: bytes) -> Path:
    p = tmp_path / "transcript.txt"
    p.write_bytes(data)
    return p


def test_lines_numbering_and_normalizing(tmp_path):
    p = _w(tmp_path, "\ufeffএক.\r\n\r\n  দুই   তিন?\nচার\n".encode("utf-8"))
    rows = parse_transcript(p, conv="sonya.txt")
    assert [(r["turn"], r["text_src"]) for r in rows] == [(1, "এক।"), (3, "দুই তিন?"), (4, "চার।")]
    assert all(r["conv"] == "sonya.txt" and r["context_prev"] is None and r["gen_state"] == "pending" for r in rows)


def test_old_mac_line_ends(tmp_path):
    rows = parse_transcript(_w(tmp_path, "এক।\rদুই।".encode()))
    assert [r["text_src"] for r in rows] == ["এক।", "দুই।"]


def test_conv_defaults_to_file_name(tmp_path):
    assert parse_transcript(_w(tmp_path, "এক।".encode()))[0]["conv"] == "transcript.txt"


def test_cut_line_marked(tmp_path):
    rows = parse_transcript(_w(tmp_path, "ভা\ufffdলো\nঠিক।".encode()))
    assert [r["gen_state"] for r in rows] == ["skipped_cut", "pending"]


@pytest.mark.parametrize("data", [b"\xff\xfe\x00\x09", "এক।".encode("utf-16"), "এক।".encode("utf-16-be"), b"\xc3\x28"])
def test_non_utf8_rejected(tmp_path, data):
    with pytest.raises(SheetError, match="the transcript must be UTF-8 text"):
        parse_transcript(_w(tmp_path, data))


@pytest.mark.parametrize("data", [b"", b"  \n\r\n\t\n", b"\xef\xbb\xbf"])
def test_empty_rejected(tmp_path, data):
    with pytest.raises(SheetError, match="the transcript has no lines"):
        parse_transcript(_w(tmp_path, data))


REAL = REPO_ROOT / "TTS-elevenlabs-data" / "sonya_transcript_15k.txt"


@pytest.mark.skipif(not REAL.exists(), reason="local data file")
def test_real_subset():
    assert len(parse_transcript(REAL)) == 97
