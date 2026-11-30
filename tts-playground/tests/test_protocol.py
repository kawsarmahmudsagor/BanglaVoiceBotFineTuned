import io

import numpy as np
import pytest

from protocol import ProtocolError, float_to_pcm16, pcm16_to_array, read_frame, write_audio, write_json


def test_round_trip_json_and_audio():
    buf = io.BytesIO()
    write_json(buf, {"ev": "loaded", "sample_rate": 24000}); write_audio(buf, b"\x01\x00\x02\x00")
    buf.seek(0)
    assert read_frame(buf) == ("J", {"ev": "loaded", "sample_rate": 24000})
    assert read_frame(buf) == ("A", b"\x01\x00\x02\x00")
    assert read_frame(buf) is None


def test_eof_mid_frame_raises():
    buf = io.BytesIO(); write_json(buf, {"a": 1}); data = buf.getvalue()[:-2]
    with pytest.raises(ProtocolError): read_frame(io.BytesIO(data))


def test_unknown_kind_raises():
    with pytest.raises(ProtocolError): read_frame(io.BytesIO(b"\x00\x00\x00\x02Xz"))


def test_pcm_conversion_clips():
    assert pcm16_to_array(float_to_pcm16(np.array([0.0, 2.0, -2.0]))).tolist() == [0, 32767, -32767]
