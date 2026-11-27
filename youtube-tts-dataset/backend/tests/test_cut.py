import json

import numpy as np
import pytest
import soundfile as sf

from ytds.pipeline.cut import (
    FADE_S,
    BadCuts,
    cut_audio,
    keep_from_removed,
    normalize_ranges,
    range_spans,
    segments,
    to_orig,
)


def test_bad_order():
    with pytest.raises(BadCuts):
        normalize_ranges([[5, 3]], 60)


def test_merge_and_drop():
    assert normalize_ranges([[10, 20], [15, 30], [50, 50.5], [70, 80]], 60) == [(10, 30)]


def test_none_whole():
    assert normalize_ranges(None, 60) == [(0.0, 60.0)]
    assert normalize_ranges([], 60) == [(0.0, 60.0)]


def test_all_beyond():
    with pytest.raises(BadCuts):
        normalize_ranges([[70, 80]], 60)


# --- removed ranges -> keep ranges
def test_keep_none_is_whole():
    assert keep_from_removed(None, 60) == [(0.0, 60.0)]
    assert keep_from_removed([], 60) == [(0.0, 60.0)]


def test_keep_complement_of_merged_removals():
    assert keep_from_removed([[15, 30], [10, 20]], 60) == [(0.0, 10.0), (30.0, 60.0)]


def test_keep_removal_at_start_and_end():
    assert keep_from_removed([[0, 10]], 60) == [(10.0, 60.0)]
    assert keep_from_removed([[50, 70]], 60) == [(0.0, 50.0)]
    assert keep_from_removed([[-5, 10], [50, 60]], 60) == [(10.0, 50.0)]


def test_keep_touching_removals_merge():
    assert keep_from_removed([[10, 20], [20, 30]], 60) == [(0.0, 10.0), (30.0, 60.0)]


def test_keep_short_removal_honoured():
    assert keep_from_removed([[10, 10.3]], 60) == [(0.0, 10.0), (10.3, 60.0)]


def test_keep_removal_beyond_end_is_whole():
    assert keep_from_removed([[70, 80]], 60) == [(0.0, 60.0)]


def test_keep_short_leftover_dropped():
    # leftovers: 0-0.5 (dropped), 30-31.5 (kept)
    assert keep_from_removed([[0.5, 30], [31.5, 60]], 60) == [(30.0, 31.5)]


def test_keep_everything_removed():
    with pytest.raises(BadCuts, match="nothing left"):
        keep_from_removed([[0, 60]], 60)
    with pytest.raises(BadCuts, match="nothing left"):
        keep_from_removed([[0, 10], [10.5, 60]], 60)  # 0.5 s leftover is too short


def test_keep_bad_order():
    with pytest.raises(BadCuts, match="before end"):
        keep_from_removed([[5, 3]], 60)
    with pytest.raises(BadCuts):
        keep_from_removed([[3, 3]], 60)


# --- joining
def _tone(tmp_path, seconds=10, sr=48000):
    t = np.arange(sr * seconds) / sr
    src = tmp_path / "in.wav"
    sf.write(src, (0.5 * np.sin(2 * np.pi * 440 * t)).astype("float32"), sr, subtype="PCM_16")
    return src, sr


def test_cut_audio_joins_without_gap(tmp_path):
    src, sr = _tone(tmp_path)
    out = tmp_path / "out"
    cmap = cut_audio(src, out, [[6, 8], [1, 3]])
    data, osr = sf.read(out / "audio.wav")
    assert osr == sr
    assert len(data) == 4 * sr
    assert [m["cut_start_s"] for m in cmap] == [0.0, 2.0]
    assert [m["orig_start_s"] for m in cmap] == [1.0, 6.0]
    assert [m["range_idx"] for m in cmap] == [0, 1]
    assert json.loads((out / "map.json").read_text()) == cmap
    assert to_orig(2.5, cmap) == pytest.approx(6.5)
    assert to_orig(1.0, cmap) == pytest.approx(2.0)
    assert to_orig(99, cmap) == pytest.approx(8.0)
    assert to_orig(-1, cmap) == pytest.approx(1.0)


def test_cut_audio_fades_at_splice(tmp_path):
    src, sr = _tone(tmp_path)
    out = tmp_path / "out"
    cut_audio(src, out, [[1, 3], [6, 8]])
    data, _ = sf.read(out / "audio.wav")
    n = int(round(FADE_S * sr))
    splice = 2 * sr
    peak = np.abs(data[sr // 2: sr]).max()
    assert peak > 0.4
    w = n // 10  # 1 ms: the 440 Hz tone reaches 0.4 there unfaded
    assert np.abs(data[splice - w: splice + w]).max() < 0.08  # faded on both sides
    assert np.abs(data[splice - n - 200: splice - n]).max() > 0.4  # outside the fade: untouched
    assert np.abs(data[splice + n: splice + n + 200]).max() > 0.4
    # no fade at the very end of the output
    assert np.abs(data[-200:]).max() > 0.4


def test_to_orig_on_splice():
    cmap = [{"range_idx": 0, "cut_start_s": 0.0, "cut_end_s": 2.0, "orig_start_s": 1.0},
            {"range_idx": 1, "cut_start_s": 2.0, "cut_end_s": 4.0, "orig_start_s": 6.0}]
    assert to_orig(2.0, cmap) == pytest.approx(6.0)  # a start on a splice: the next kept part
    assert to_orig(2.0, cmap, end=True) == pytest.approx(3.0)  # an end on a splice: the previous kept part
    assert to_orig(4.0, cmap, end=True) == pytest.approx(8.0)
    assert to_orig(0.0, cmap, end=True) == pytest.approx(1.0)


def test_to_orig_in_a_gap_of_a_legacy_map():
    """Legacy maps joined keep ranges with 2 s silence: a start in a gap maps to the next part, an end to the
    previous one."""
    cmap = [{"range_idx": 0, "cut_start_s": 0.0, "cut_end_s": 10.0, "orig_start_s": 0.0},
            {"range_idx": 1, "cut_start_s": 12.0, "cut_end_s": 22.0, "orig_start_s": 30.0}]
    assert to_orig(11.0, cmap) == pytest.approx(30.0)
    assert to_orig(11.0, cmap, end=True) == pytest.approx(10.0)
    assert to_orig(10.0, cmap) == pytest.approx(30.0)  # a start at a part's end: next part
    assert to_orig(10.0, cmap, end=True) == pytest.approx(10.0)
    assert to_orig(12.0, cmap, end=True) == pytest.approx(10.0)  # an end at a part's start: previous part
    assert to_orig(14.0, cmap) == pytest.approx(32.0)
    assert to_orig(20.0, cmap, end=True) == pytest.approx(38.0)
    assert to_orig(-1.0, cmap, end=True) == pytest.approx(0.0)
    assert to_orig(99.0, cmap) == pytest.approx(40.0)


def test_range_spans_is_one_continuous_span():
    cmap = [{"range_idx": 0, "cut_start_s": 0.0, "cut_end_s": 2.0, "orig_start_s": 1.0},
            {"range_idx": 1, "cut_start_s": 2.0, "cut_end_s": 4.0, "orig_start_s": 6.0}]
    assert range_spans(cmap) == [(0, 0.0, 4.0)]
    assert segments(cmap) == [(0, 0.0, 2.0), (1, 2.0, 4.0)]


def test_cut_none_whole(tmp_path):
    src = tmp_path / "in.wav"
    sf.write(src, np.zeros((16000 * 3, 2), dtype="float32"), 16000, subtype="PCM_16")
    cmap = cut_audio(src, tmp_path / "o", None)
    assert cmap == [{"range_idx": 0, "cut_start_s": 0.0, "cut_end_s": 3.0, "orig_start_s": 0.0}]
    assert sf.read(tmp_path / "o" / "audio.wav")[0].shape == (48000, 2)
