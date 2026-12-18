"""Audio cache and reuse for quick responses / fillers.

Saves synthesized quick response audio to disk (storage/audio_cache/quick_responses/)
and caches PCM frames in memory.
When an exact or fuzzy/similar quick response is produced again (e.g. >= 82% similarity
with entity match), the cached audio is reused immediately, achieving ~0ms TTFB and
saving TTS credits.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import threading
import time
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from livekit.agents import APIConnectOptions, DEFAULT_API_CONNECT_OPTIONS, tts, utils

logger = logging.getLogger("agent.audio_cache")

_PUNCT_RE = re.compile(r"[।,\.\?!\-\"\':;\(\)\[\]–—]")


def normalize_text(text: str) -> str:
    """Normalizes Bengali/English text by removing punctuation and extra whitespace."""
    cleaned = _PUNCT_RE.sub(" ", text)
    return " ".join(cleaned.lower().split())


def text_similarity(a: str, b: str) -> float:
    """Computes similarity ratio (0.0 to 1.0) between two strings."""
    return difflib.SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


# Area & property entity matchers to avoid slot collisions across different locations/bedrooms
_LOC_PATTERNS = [
    ("mirpur", re.compile(r"মিরপুর|mirpur", re.I)),
    ("uttara", re.compile(r"উত্তরা|uttara", re.I)),
    ("gulshan", re.compile(r"গুলশান|gulshan", re.I)),
    ("banani", re.compile(r"বনানী|banani", re.I)),
    ("dhanmondi", re.compile(r"ধানমন্ডি|ধানমণ্ডি|dhanmondi", re.I)),
    ("mohammadpur", re.compile(r"মোহাম্মদপুর|mohammadpur", re.I)),
    ("bashundhara", re.compile(r"বসুন্ধরা|bashundhara", re.I)),
    ("baridhara", re.compile(r"বারিধারা|baridhara", re.I)),
    ("mohakhali", re.compile(r"মহাখালী|mohakhali", re.I)),
    ("badda", re.compile(r"বাড্ডা|badda", re.I)),
    ("rampura", re.compile(r"রামপুরা|rampura", re.I)),
    ("khilgaon", re.compile(r"খিলগাঁও|khilgaon", re.I)),
]

_BED_PATTERNS = [
    ("bed_1", re.compile(r"এক\s*রুম|১\s*রুম|one\s*bed|1\s*bed", re.I)),
    ("bed_2", re.compile(r"দুই\s*রুম|২\s*রুম|two\s*bed|2\s*bed", re.I)),
    ("bed_3", re.compile(r"তিন\s*রুম|৩\s*রুম|three\s*bed|3\s*bed", re.I)),
    ("bed_4", re.compile(r"চার\s*রুম|৪\s*রুম|four\s*bed|4\s*bed", re.I)),
]

_SIZE_PATTERNS = [
    ("size_1000", re.compile(r"হাজার|১০০০|1000", re.I)),
    ("size_1200", re.compile(r"বারোশো|১২০০|1200", re.I)),
    ("size_1300", re.compile(r"তেরোশো|১৩০০|1300", re.I)),
    ("size_1400", re.compile(r"চৌদ্দশো|১৪০০|1400", re.I)),
    ("size_1500", re.compile(r"পনেরোশো|১৫০০|1500", re.I)),
    ("size_1600", re.compile(r"ষোলোশো|১৬০০|1600", re.I)),
]


def extract_entities(text: str) -> list[str]:
    """Extracts core slot entities (location, bedrooms, size) from text to ensure
    fuzzy matching never confuses e.g. Mirpur with Gulshan."""
    entities: list[str] = []
    for code, pat in _LOC_PATTERNS:
        if pat.search(text):
            entities.append(f"loc_{code}")
    for code, pat in _BED_PATTERNS:
        if pat.search(text):
            entities.append(code)
    for code, pat in _SIZE_PATTERNS:
        if pat.search(text):
            entities.append(code)
    return sorted(entities)


@dataclass
class CachedAudioItem:
    id: str
    text: str
    normalized_text: str
    file_name: str
    voice_id: str
    sample_rate: int
    num_channels: int
    duration: float
    entities: list[str] = field(default_factory=list)
    pcm_data: bytes | None = None
    use_count: int = 0
    created_at: float = 0.0
    last_used_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("pcm_data", None)
        return d


class AudioCache:
    """Manages persistent and in-memory audio storage for quick responses."""

    def __init__(self, storage_dir: Path | str | None = None):
        if storage_dir is None:
            # Default to backend/storage/audio_cache/quick_responses
            base = Path(__file__).resolve().parent.parent.parent
            self.storage_dir = base / "storage" / "audio_cache" / "quick_responses"
        else:
            self.storage_dir = Path(storage_dir)

        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.storage_dir / "index.json"
        self._entries: list[CachedAudioItem] = []
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.index_path.exists():
                return
            try:
                with open(self.index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                items = []
                for entry_data in data.get("entries", []):
                    item = CachedAudioItem(
                        id=entry_data["id"],
                        text=entry_data["text"],
                        normalized_text=entry_data["normalized_text"],
                        file_name=entry_data["file_name"],
                        voice_id=entry_data.get("voice_id", ""),
                        sample_rate=entry_data.get("sample_rate", 24000),
                        num_channels=entry_data.get("num_channels", 1),
                        duration=entry_data.get("duration", 0.0),
                        entities=entry_data.get("entities", []),
                        use_count=entry_data.get("use_count", 0),
                        created_at=entry_data.get("created_at", 0.0),
                        last_used_at=entry_data.get("last_used_at", 0.0),
                    )
                    # Preload PCM if file exists
                    wav_file = self.storage_dir / item.file_name
                    if wav_file.exists():
                        try:
                            item.pcm_data = self._read_wav(wav_file)
                            items.append(item)
                        except Exception as e:
                            logger.warning("Could not read cached WAV %s: %s", wav_file, e)
                self._entries = items
                logger.info("Loaded %d cached quick response audio items from %s", len(self._entries), self.storage_dir)
            except Exception as e:
                logger.warning("Failed to load audio cache index: %s", e)

    def _save_index(self) -> None:
        try:
            data = {"entries": [e.to_dict() for e in self._entries]}
            tmp_path = self.index_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            tmp_path.replace(self.index_path)
        except Exception as e:
            logger.warning("Failed to save audio cache index: %s", e)

    def _read_wav(self, path: Path) -> bytes:
        with wave.open(str(path), "rb") as wf:
            return wf.readframes(wf.getnframes())

    def _write_wav(self, path: Path, pcm_data: bytes, sample_rate: int, num_channels: int) -> float:
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(num_channels)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_data)
        return len(pcm_data) / (sample_rate * num_channels * 2)

    def load_pcm(self, item: CachedAudioItem) -> bytes:
        if item.pcm_data is not None:
            return item.pcm_data
        wav_file = self.storage_dir / item.file_name
        pcm = self._read_wav(wav_file)
        item.pcm_data = pcm
        return pcm

    def find(
        self,
        text: str,
        voice_id: str | None = None,
        entities: list[str] | None = None,
        min_similarity: float = 0.82,
    ) -> tuple[CachedAudioItem, float] | None:
        """Finds an exact or fuzzy matching cached audio item.
        Enforces strict entity matching (e.g. location, bedrooms) so different slots
        are never confused.
        """
        norm = normalize_text(text)
        if not norm:
            return None

        if entities is None:
            entities = extract_entities(text)

        with self._lock:
            # 1. Exact match pass
            for item in self._entries:
                if voice_id and item.voice_id and item.voice_id != voice_id:
                    continue
                if item.entities != entities:
                    continue
                if item.normalized_text == norm:
                    return item, 1.0

            # 2. Fuzzy match pass
            best_item: CachedAudioItem | None = None
            best_ratio = 0.0

            for item in self._entries:
                if voice_id and item.voice_id and item.voice_id != voice_id:
                    continue
                # Entity constraint: must match exact slot entities
                if item.entities != entities:
                    continue

                ratio = difflib.SequenceMatcher(None, norm, item.normalized_text).ratio()
                if ratio >= min_similarity and ratio > best_ratio:
                    best_ratio = ratio
                    best_item = item

            if best_item is not None:
                return best_item, best_ratio

            return None

    def record_hit(self, item: CachedAudioItem) -> None:
        with self._lock:
            item.use_count += 1
            item.last_used_at = time.time()
            self._save_index()

    def save(
        self,
        text: str,
        pcm_data: bytes,
        sample_rate: int,
        num_channels: int = 1,
        voice_id: str | None = None,
        entities: list[str] | None = None,
    ) -> CachedAudioItem:
        """Saves synthesized PCM data to disk and registers it in the cache."""
        norm = normalize_text(text)
        if entities is None:
            entities = extract_entities(text)

        voice_key = voice_id or "default"
        hash_input = f"{voice_key}:{norm}:{','.join(entities)}"
        item_id = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()[:12]
        file_name = f"{item_id}.wav"
        wav_path = self.storage_dir / file_name

        with self._lock:
            # Check if already saved
            for existing in self._entries:
                if existing.id == item_id:
                    existing.use_count += 1
                    existing.last_used_at = time.time()
                    self._save_index()
                    return existing

            duration = self._write_wav(wav_path, pcm_data, sample_rate, num_channels)
            now = time.time()
            item = CachedAudioItem(
                id=item_id,
                text=text,
                normalized_text=norm,
                file_name=file_name,
                voice_id=voice_id or "",
                sample_rate=sample_rate,
                num_channels=num_channels,
                duration=round(duration, 2),
                entities=entities,
                pcm_data=pcm_data,
                use_count=1,
                created_at=now,
                last_used_at=now,
            )
            self._entries.append(item)
            self._save_index()
            logger.info(
                "AudioCache SAVED: '%s' (id: %s, duration: %.2fs, entities: %s)",
                text,
                item_id,
                duration,
                entities,
            )
            return item


# Global cache singleton
_CACHE_INSTANCE: AudioCache | None = None


def get_audio_cache() -> AudioCache:
    global _CACHE_INSTANCE
    if _CACHE_INSTANCE is None:
        _CACHE_INSTANCE = AudioCache()
    return _CACHE_INSTANCE


class CachedChunkedStream(tts.ChunkedStream):
    """ChunkedStream that emits pre-synthesized PCM audio in ~0ms."""

    def __init__(
        self,
        *,
        tts_instance: tts.TTS,
        input_text: str,
        pcm_data: bytes,
        sample_rate: int,
        num_channels: int = 1,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        super().__init__(tts=tts_instance, input_text=input_text, conn_options=conn_options)
        self._pcm_data = pcm_data
        self._sample_rate = sample_rate
        self._num_channels = num_channels

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._sample_rate,
            num_channels=self._num_channels,
            mime_type="audio/pcm",
        )
        output_emitter.push(self._pcm_data)
        output_emitter.flush()


class InterceptingChunkedStream(tts.ChunkedStream):
    """ChunkedStream that proxies upstream TTS while capturing PCM audio
    to save into AudioCache upon successful completion."""

    def __init__(
        self,
        *,
        tts_instance: tts.TTS,
        input_text: str,
        upstream: tts.ChunkedStream,
        cache: AudioCache,
        voice_id: str | None,
        sample_rate: int,
        num_channels: int = 1,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ):
        super().__init__(tts=tts_instance, input_text=input_text, conn_options=conn_options)
        self._upstream = upstream
        self._cache = cache
        self._voice_id = voice_id
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._captured = bytearray()

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        output_emitter.initialize(
            request_id=utils.shortuuid(),
            sample_rate=self._sample_rate,
            num_channels=self._num_channels,
            mime_type="audio/pcm",
        )
        try:
            async for audio in self._upstream:
                raw = audio.frame.data.tobytes()
                self._captured.extend(raw)
                output_emitter.push(raw)
            output_emitter.flush()
        except Exception:
            raise

        # Save to cache if complete and is a short quick response phrase
        clean = self._input_text.strip()
        word_count = len(clean.split())
        if self._captured and 0 < word_count <= 14:
            try:
                self._cache.save(
                    text=clean,
                    pcm_data=bytes(self._captured),
                    sample_rate=self._sample_rate,
                    num_channels=self._num_channels,
                    voice_id=self._voice_id,
                )
            except Exception as e:
                logger.warning("Failed to save audio to cache: %s", e)


class AudioCachingTTS(tts.TTS):
    """Wraps a livekit.agents.tts.TTS provider to provide instant cache hits
    and automatic caching of quick responses."""

    def __init__(
        self,
        wrapped_tts: tts.TTS,
        cache: AudioCache | None = None,
        voice_id: str | None = None,
    ):
        super().__init__(
            capabilities=wrapped_tts.capabilities,
            sample_rate=wrapped_tts.sample_rate,
            num_channels=wrapped_tts.num_channels,
        )
        self._wrapped = wrapped_tts
        self._cache = cache or get_audio_cache()
        self._voice_id = voice_id or getattr(wrapped_tts, "voice_id", None) or ""
        self._wrapped.on("metrics_collected", self._forward_metrics)
        self._wrapped.on("error", self._forward_error)

    def _forward_metrics(self, *args, **kwargs):
        self.emit("metrics_collected", *args, **kwargs)

    def _forward_error(self, *args, **kwargs):
        self.emit("error", *args, **kwargs)

    @property
    def model(self) -> str:
        return self._wrapped.model

    @property
    def provider(self) -> str:
        return self._wrapped.provider

    def prewarm(self) -> None:
        self._wrapped.prewarm()

    async def aclose(self) -> None:
        self._wrapped.off("metrics_collected", self._forward_metrics)
        self._wrapped.off("error", self._forward_error)
        await self._wrapped.aclose()

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        clean = text.strip()
        word_count = len(clean.split())

        # Check cache for quick responses (under 14 words)
        if 0 < word_count <= 14:
            match = self._cache.find(clean, voice_id=self._voice_id)
            if match is not None:
                item, ratio = match
                logger.info(
                    "TTS AudioCache HIT: '%s' -> matched '%s' (similarity: %.2f, duration: %.2fs)",
                    clean,
                    item.text,
                    ratio,
                    item.duration,
                )
                self._cache.record_hit(item)
                return CachedChunkedStream(
                    tts_instance=self,
                    input_text=clean,
                    pcm_data=item.pcm_data or self._cache.load_pcm(item),
                    sample_rate=self.sample_rate,
                    num_channels=self.num_channels,
                    conn_options=conn_options,
                )

        logger.debug("TTS AudioCache MISS: '%s' -> synthesizing via %s", clean, self._wrapped.provider)
        upstream = self._wrapped.synthesize(text, conn_options=conn_options)
        return InterceptingChunkedStream(
            tts_instance=self,
            input_text=text,
            upstream=upstream,
            cache=self._cache,
            voice_id=self._voice_id,
            sample_rate=self.sample_rate,
            num_channels=self.num_channels,
            conn_options=conn_options,
        )
