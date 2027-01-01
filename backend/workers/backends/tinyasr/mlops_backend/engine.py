"""The native tinyasr library (built by voice-agent/scripts/build_tinyasr.sh), used by the eval: it scores the exported
int4 model exactly as the voice agents will run it. Same C API as voice-agent/server/voicebot/bn/tinyasr_stt.py."""
from __future__ import annotations

import ctypes
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API_VERSION = 10


def library_path() -> Path:
    return Path(os.environ.get("TINYASR_LIB") or Path.home() / ".cache" / "tinyasr" / "libtinyasr.so")


def load_library() -> ctypes.CDLL:
    path = library_path()
    if not path.is_file():
        raise RuntimeError(f"{path} is missing: run voice-agent/scripts/build_tinyasr.sh")
    lib = ctypes.CDLL(str(path))
    ptr, text, size, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    for name, result, args in (
        ("tinyasr_version", u32, []), ("tinyasr_load", ptr, [text, size, text, size, text, size]),
        ("tinyasr_free", None, [ptr]), ("tinyasr_set_threads", None, [ptr, u32]),
        ("tinyasr_file_new", ptr, [ptr, text, u32, text, size]), ("tinyasr_file_push", None, [ptr, ptr, size]),
        ("tinyasr_file_finish", None, [ptr]), ("tinyasr_file_next", text, [ptr]), ("tinyasr_file_free", None, [ptr]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    if lib.tinyasr_version() != API_VERSION:
        raise RuntimeError(f"{path} has API version {lib.tinyasr_version()}, expected {API_VERSION}")
    return lib


def words_text(words: list[dict]) -> str:
    return " ".join("".join(("" if w.get("join") else " ") + str(w.get("text", "")) for w in words).split())


class Recognizer:
    """One loaded model; transcribe_files runs many clips at once (one thread per clip, the models are shared)."""

    def __init__(self, model: Path, vad: Path, lang: str, workers: int = 16):
        self.lib, self.lang, self.workers = load_library(), lang.encode(), workers
        self._bytes = gzip.decompress(Path(model).read_bytes()), gzip.decompress(Path(vad).read_bytes())
        err = ctypes.create_string_buffer(512)
        asr, det = self._bytes
        self.handle = self.lib.tinyasr_load(asr, len(asr), det, len(det), err, len(err))
        if not self.handle:
            raise RuntimeError(f"{model} was refused: {err.value.decode(errors='replace')}")
        self.lib.tinyasr_set_threads(self.handle, 1)

    def transcribe(self, audio) -> str:
        """audio: contiguous float32 mono at 16 kHz."""
        err = ctypes.create_string_buffer(512)
        f = self.lib.tinyasr_file_new(self.handle, self.lang, 0, err, len(err))
        if not f:
            raise RuntimeError(err.value.decode(errors="replace"))
        try:
            self.lib.tinyasr_file_push(f, audio.ctypes.data, len(audio))
            self.lib.tinyasr_file_finish(f)
            words: list[dict] = []
            while (piece := self.lib.tinyasr_file_next(f)) is not None:
                words += json.loads(piece)
            return words_text(words)
        finally:
            self.lib.tinyasr_file_free(f)

    def transcribe_files(self, paths: list[str]) -> list[str]:
        from app.core.backend_kit.audio import load_audio

        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda p: self.transcribe(load_audio(p, 16000)), paths))

    def close(self) -> None:
        if self.handle:
            self.lib.tinyasr_free(self.handle)
            self.handle = None
