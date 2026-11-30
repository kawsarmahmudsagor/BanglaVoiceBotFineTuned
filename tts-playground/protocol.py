"""Framed stdout/stdin protocol between the UI process and the TTS worker processes.

Frame: 4-byte big-endian length (of kind + payload), 1-byte kind, payload.
Kind b"J" = UTF-8 JSON object; kind b"A" = int16 little-endian mono PCM.
"""
from __future__ import annotations

import json
import struct
from typing import BinaryIO

import numpy as np


class ProtocolError(Exception):
    pass


def _write(out: BinaryIO, kind: bytes, payload: bytes) -> None:
    out.write(struct.pack(">I", len(payload) + 1) + kind + payload)
    out.flush()


def write_json(out: BinaryIO, obj: dict) -> None:
    _write(out, b"J", json.dumps(obj, ensure_ascii=False).encode("utf-8"))


def write_audio(out: BinaryIO, pcm: bytes) -> None:
    _write(out, b"A", pcm)


def _read_exact(inp: BinaryIO, n: int) -> bytes:
    data = b""
    while len(data) < n:
        chunk = inp.read(n - len(data))
        if not chunk:
            break
        data += chunk
    return data


def read_frame(inp: BinaryIO) -> tuple[str, dict | bytes] | None:
    """Next frame as ("J", dict) or ("A", bytes); None on clean EOF before a frame."""
    header = _read_exact(inp, 4)
    if not header:
        return None
    if len(header) < 4:
        raise ProtocolError("EOF inside frame header")
    (length,) = struct.unpack(">I", header)
    body = _read_exact(inp, length)
    if length < 1 or len(body) < length:
        raise ProtocolError("EOF inside frame body")
    kind, payload = body[:1], body[1:]
    if kind == b"J":
        return "J", json.loads(payload.decode("utf-8"))
    if kind == b"A":
        return "A", payload
    raise ProtocolError(f"unknown frame kind {kind!r}")


def float_to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2").tobytes()


def pcm16_to_array(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2")
