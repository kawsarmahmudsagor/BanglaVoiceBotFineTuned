"""Start call greeting: the voice's reference clip, sent as ready PCM (no synthesis)."""
import numpy as np
import soundfile as sf

from voicebot.audio_io import BrowserAudio
from voicebot.greeting import clip_pcm


def test_clip_pcm_is_mono_s16_at_the_output_rate(tmp_path):
    p = tmp_path / "a.wav"
    t = np.linspace(0, 1, 16000, endpoint=False)
    sf.write(p, np.stack([0.5 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1), 16000)
    pcm = clip_pcm(p, 24000, 1)
    a = np.frombuffer(pcm, "<i2")
    assert len(a) == 24000
    assert 0.45 * 32767 < np.abs(a).max() <= 0.5 * 32767 + 2


def test_clip_pcm_duplicates_mono_for_stereo_output(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, np.full(2400, 0.25), 24000)
    a = np.frombuffer(clip_pcm(p, 24000, 2), "<i2")
    assert len(a) == 4800 and (a[0::2] == a[1::2]).all() and abs(int(a[0]) - 8192) <= 1


def test_browser_audio_play_pcm_sends_everything_and_returns_seconds():
    sent, firsts = [], []
    audio = BrowserAudio(None, {"sample_rate": 24000})
    audio.set_sink(sent.append)
    pcm = b"\x01\x00" * 36000
    assert audio.play_pcm(pcm, lambda: firsts.append(1)) == 1.5
    assert b"".join(sent) == pcm and len(sent) > 1 and firsts == [1]


def test_browser_audio_play_pcm_stops_after_a_cut():
    sent = []
    audio = BrowserAudio(None, {"sample_rate": 24000})
    audio.set_sink(lambda b: (sent.append(b), audio.cut()))   # the user cuts right after the first chunk
    assert audio.play_pcm(b"\x00\x00" * 48000, lambda: None) < 0.2 and len(sent) == 1


def test_browser_audio_play_pcm_without_a_sink_sends_nothing():
    audio = BrowserAudio(None, {"sample_rate": 24000})
    assert audio.play_pcm(b"\x00\x00" * 2400, lambda: None) == 0.0
