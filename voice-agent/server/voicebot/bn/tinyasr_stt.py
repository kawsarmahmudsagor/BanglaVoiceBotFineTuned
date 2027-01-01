"""tinyasr speech-to-text on the CPU (https://github.com/dkaraush/tinyasr, Apache-2.0): about 35 MB per model, no GPU
memory, writes punctuation, digits as 0-9 and English words in Latin letters. Bangla and Arabic are in the catalog;
fine-tuned runs of the training platform (export format "tzf") use the same engine.

TinyAsrEngine is a RealtimeSTT transcription engine, like voicebot.bn.ctc_stt: register() adds it to the factory as
"tinyasr". The native library is built on the machine by voice-agent/scripts/build_tinyasr.sh; without it the
catalog leaves these models out (voicebot.bn.runs)."""
from __future__ import annotations

import ctypes
import gzip
import json
import os
from pathlib import Path

import numpy as np

ENGINE_NAME = "tinyasr"
SR = 16000
MIN_SAMPLES = SR // 10   # shorter than 0.1 s: nothing to hear
API_VERSION = 10         # the C API this file is written for (tinyasr_version)
VAD_FILE = "silero_vad.onnx.gz"
REPO = "TelegramMessenger/TinyASR"
REVISION = "688bb321efd4609a4ff1378647faba0a6ce4e48e"


def register() -> bool:
    """Add the engine to RealtimeSTT's factory (idempotent). False when RealtimeSTT is not installed."""
    try:
        from RealtimeSTT.transcription_engines import factory
    except ImportError:
        return False
    factory.ENGINE_CLASS_PATHS.setdefault(ENGINE_NAME, (__name__, "TinyAsrEngine"))
    return True


def library_path() -> Path:
    """The built library: $TINYASR_LIB, else where build_tinyasr.sh puts it."""
    return Path(os.environ.get("TINYASR_LIB") or Path.home() / ".cache" / "tinyasr" / "libtinyasr.so")


def available() -> bool:
    return library_path().is_file()


def hub_file(name: str, repo: str = REPO, revision: str | None = REVISION) -> Path:
    """One file of the Hugging Face repo, from the local cache when it is there (a call must not wait for the network)."""
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo, name, revision=revision, local_files_only=True))
    except FileNotFoundError:   # LocalEntryNotFoundError: not downloaded yet
        return Path(hf_hub_download(repo, name, revision=revision))


def model_files(model: str, options: dict) -> tuple[Path, Path]:
    """(recognizer, voice detector). model: a local folder with model.tzf.gz (a fine-tuned run's export), or a
    Hugging Face repo with options["file"]. The voice detector comes from the folder, else from tinyasr's own repo."""
    folder = Path(model)
    if folder.is_dir():
        vad = folder / VAD_FILE
        return folder / "model.tzf.gz", vad if vad.is_file() else hub_file("models/" + VAD_FILE)
    revision = options.get("revision")
    return hub_file(options["file"], model, revision), hub_file("models/" + VAD_FILE, model, revision)


def read_file(path: Path) -> bytes:
    data = path.read_bytes()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def words_text(words: list[dict]) -> str:
    """The words of tinyasr_file_next as one line; "join" means no space before the word."""
    return " ".join("".join(("" if w.get("join") else " ") + str(w.get("text", "")) for w in words).split())


def _library(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    ptr, text, size, u32 = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32
    for name, result, args in (
        ("tinyasr_version", u32, []),
        ("tinyasr_load", ptr, [text, size, text, size, text, size]),
        ("tinyasr_free", None, [ptr]),
        ("tinyasr_set_threads", None, [ptr, u32]),
        ("tinyasr_file_new", ptr, [ptr, text, u32, text, size]),
        ("tinyasr_file_push", None, [ptr, ptr, size]),
        ("tinyasr_file_finish", None, [ptr]),
        ("tinyasr_file_next", text, [ptr]),
        ("tinyasr_file_free", None, [ptr]),
    ):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = result, args
    if lib.tinyasr_version() != API_VERSION:
        raise RuntimeError(f"{path} has API version {lib.tinyasr_version()}, expected {API_VERSION}")
    return lib


class TinyAsrModel:
    def __init__(self, recognizer: Path, vad: Path, language: str, threads: int = 4, beam: int = 0):
        self.lib = _library(library_path())
        self.language, self.beam = language.encode(), beam
        self._bytes = read_file(recognizer), read_file(vad)   # kept: the library may read from them later
        err = ctypes.create_string_buffer(512)
        asr, det = self._bytes
        self.handle = self.lib.tinyasr_load(asr, len(asr), det, len(det), err, len(err))
        if not self.handle:
            raise RuntimeError(err.value.decode(errors="replace") or "the model was refused")
        self.lib.tinyasr_set_threads(self.handle, threads)
        self.lib.tinyasr_file_free(self._new_file())   # a language the model doesn't have fails here, not in a call

    def _new_file(self) -> int:
        err = ctypes.create_string_buffer(512)
        file = self.lib.tinyasr_file_new(self.handle, self.language, self.beam, err, len(err))
        if not file:
            raise RuntimeError(err.value.decode(errors="replace"))
        return file

    def transcribe(self, audio: np.ndarray) -> str:
        """audio: float32 mono, 16 kHz."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if len(audio) < MIN_SAMPLES:
            return ""
        file = self._new_file()
        try:
            self.lib.tinyasr_file_push(file, audio.ctypes.data, len(audio))
            self.lib.tinyasr_file_finish(file)
            words: list[dict] = []
            while (piece := self.lib.tinyasr_file_next(file)) is not None:
                words += json.loads(piece)
            return words_text(words)
        finally:
            self.lib.tinyasr_file_free(file)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.tinyasr_free(self.handle)
            self.handle = None


try:
    from RealtimeSTT.transcription_engines.base import (BaseTranscriptionEngine, TranscriptionEngineError,
                                                        TranscriptionInfo, TranscriptionResult)
except ImportError:  # the server venv without the runtime extra: register() returns False, nothing builds the engine
    pass
else:
    class TinyAsrEngine(BaseTranscriptionEngine):
        """config.model: the Hugging Face repo or a run's export folder. engine_options: lang, file, revision,
        threads, beam."""

        engine_name = ENGINE_NAME
        supports_streaming = False

        def __init__(self, config):
            super().__init__(config)
            opts = dict(config.engine_options or {})
            self.lang = str(opts.get("lang", "bn"))
            try:
                self.model = TinyAsrModel(*model_files(config.model, opts), self.lang, int(opts.get("threads", 4)),
                                          int(opts.get("beam", 0)))
            except Exception as exc:
                raise TranscriptionEngineError(f"{config.model} could not be loaded: {exc}") from exc

        def transcribe(self, audio, language=None, use_prompt=True, **kwargs) -> TranscriptionResult:
            audio = np.asarray(self._normalize_audio(audio), dtype=np.float32)
            return TranscriptionResult(text=self.model.transcribe(audio),
                                       info=TranscriptionInfo(language=self.lang, language_probability=1.0))
