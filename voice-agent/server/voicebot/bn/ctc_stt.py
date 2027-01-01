"""Small Bangla CTC speech-to-text on the CPU: Noobbbbb/whisper-small-bn-ctc-lite (56 MB int8 ONNX, by Md Hasibur
Rahman, https://github.com/evan-cse/bangla-speech-to-text). No GPU memory; writes punctuation and may write numbers
as Bangla digits. Licence: the author's repo says CC BY-NC 4.0 (no commercial use), so it is here for testing.

CtcSTTEngine is a RealtimeSTT transcription engine, like voicebot.bn.openrouter_stt: register() adds it to the engine
factory as "bangla_ctc", so a catalog entry with engine = "bangla_ctc" builds an AudioToTextRecorder like the other
models (VAD, turn end and the P7 chunked decode are unchanged). The model reads finished audio, which is what the
recorder hands it. The weights come from Hugging Face at the first load and from the local cache after that."""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np

ENGINE_NAME = "bangla_ctc"
SR = 16000
FRAME = 320             # samples per output frame (20 ms)
LONGEST_S = 15          # longer audio is cut at a quiet place; the model takes 30 s at most
MIN_SAMPLES = SR // 10  # shorter than 0.1 s: nothing to hear
MARKS = "।,?!"
FILES = ("onnx/model_int8.onnx", "onnx/vocab.json", "onnx/marks.json")


def register() -> bool:
    """Add the engine to RealtimeSTT's factory (idempotent). False when RealtimeSTT is not installed."""
    try:
        from RealtimeSTT.transcription_engines import factory
    except ImportError:
        return False
    factory.ENGINE_CLASS_PATHS.setdefault(ENGINE_NAME, (__name__, "CtcSTTEngine"))
    return True


def model_folder(repo: str, revision: str | None = None) -> Path:
    """The folder with the ONNX files: a local folder as it is, else the Hugging Face cache (downloaded once)."""
    if Path(repo).is_dir():
        return Path(repo)
    from huggingface_hub import snapshot_download

    kw = dict(revision=revision, allow_patterns=list(FILES))
    try:   # offline first: a call must not wait for, or fail on, the network
        root = Path(snapshot_download(repo, local_files_only=True, **kw))
        if all((root / f).is_file() for f in FILES):
            return root / "onnx"
    except FileNotFoundError:   # LocalEntryNotFoundError: not downloaded yet
        pass
    return Path(snapshot_download(repo, **kw)) / "onnx"


def split_long(audio: np.ndarray, longest_s: float = LONGEST_S) -> list[np.ndarray]:
    """Pieces of at most longest_s, each cut at the quietest 0.2 s in the second half of the piece."""
    longest, step = int(longest_s * SR), SR // 5
    pieces = []
    while len(audio) > longest:
        starts = range(longest // 2, longest - step + 1, step)
        energy = [float(np.mean(audio[s:s + step] ** 2)) for s in starts]
        cut = starts[int(np.argmin(energy))] + step // 2
        pieces.append(audio[:cut])
        audio = audio[cut:]
    return [*pieces, audio]


def log_mel(piece: np.ndarray, filters: np.ndarray) -> np.ndarray:
    """Whisper's log-mel features, [1, 80, frames]. filters: [80, 201]."""
    piece = np.pad(piece, (0, -len(piece) % FRAME))
    piece = np.pad(piece, 200, mode="reflect").astype(np.float64)
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
    frames = np.lib.stride_tricks.sliding_window_view(piece, 400)[::160]
    power = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2
    mel = np.log10(np.maximum(power @ filters.T, 1e-10))[:-1].T
    mel = np.maximum(mel, mel.max() - 8.0)
    return ((mel + 4.0) / 4.0).astype(np.float32)[None]


def ctc_text(ids, vocab: list[str]) -> str:
    """Greedy CTC: a repeated id counts once, 0 is the blank. Never two marks in a row."""
    ids = np.asarray(ids)
    keep = np.ones(len(ids), dtype=bool)
    keep[1:] = ids[1:] != ids[:-1]
    text = "".join(vocab[i] for i in ids[keep & (ids != 0)])
    text = re.sub(f"([{MARKS}])[{MARKS}]+", r"\1", " ".join(text.split()))
    return unicodedata.normalize("NFC", text)


def drop_noise(text: str) -> str:
    """Silence and noise come out as vowel signs without a letter ("ে ে বা ।"): drop those words. A mark left alone
    joins the word before it."""
    words: list[str] = []
    for word in text.split():
        if any(c.isalnum() for c in word):
            words.append(word)
        elif words and word in MARKS and words[-1][-1] not in MARKS:
            words[-1] += word
    text = " ".join(words)
    # Nothing but one bare consonant ("ত।") is what silence gives, never an answer.
    return "" if re.fullmatch(f"[ক-হ][{MARKS}]?", text) else text


class CtcModel:
    def __init__(self, folder: Path, threads: int = 4):
        import onnxruntime
        from faster_whisper.feature_extractor import FeatureExtractor

        self.vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.mark_push = json.loads((folder / "marks.json").read_text(encoding="utf-8"))["mark_push"]
        self.mark_ids = [self.vocab.index(m) for m in MARKS]
        # librosa's filters up to rounding. The int8 model reacts even to that: some letters differ from the author's
        # script on the same audio, with the same error rate.
        self.filters = np.asarray(FeatureExtractor.get_mel_filters(SR, 400, n_mels=80))
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        # The threads otherwise spin between decodes and keep that many cores busy during the whole call.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = onnxruntime.InferenceSession(str(folder / "model_int8.onnx"), options,
                                                    providers=["CPUExecutionProvider"])

    def transcribe(self, audio: np.ndarray) -> str:
        """audio: float32 mono, 16 kHz."""
        out = []
        for piece in split_long(audio):
            if len(piece) < MIN_SAMPLES:
                continue
            scores = self.session.run(None, {"mel": log_mel(piece, self.filters)})[0][0]
            scores[:, self.mark_ids] += self.mark_push
            out.append(ctc_text(scores.argmax(axis=1), self.vocab))
        return drop_noise(" ".join(out))


try:
    from RealtimeSTT.transcription_engines.base import (BaseTranscriptionEngine, TranscriptionEngineError,
                                                        TranscriptionInfo, TranscriptionResult)
except ImportError:  # the server venv without the runtime extra: register() returns False, nothing builds the engine
    pass
else:
    class CtcSTTEngine(BaseTranscriptionEngine):
        """config.model: the Hugging Face repo or a local folder. engine_options: revision, threads."""

        engine_name = ENGINE_NAME
        supports_streaming = False

        def __init__(self, config):
            super().__init__(config)
            opts = dict(config.engine_options or {})
            try:
                self.model = CtcModel(model_folder(config.model, opts.get("revision")), int(opts.get("threads", 4)))
            except Exception as exc:
                raise TranscriptionEngineError(f"{config.model} could not be loaded: {exc}") from exc

        def transcribe(self, audio, language=None, use_prompt=True, **kwargs) -> TranscriptionResult:
            audio = np.asarray(self._normalize_audio(audio), dtype=np.float32)
            return TranscriptionResult(text=self.model.transcribe(audio),
                                       info=TranscriptionInfo(language="bn", language_probability=1.0))
