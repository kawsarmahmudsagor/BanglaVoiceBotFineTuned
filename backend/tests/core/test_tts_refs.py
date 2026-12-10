from app.core.tts_refs import pick_reference


def row(sid, speaker, dur, text="একটা বাক্য।"):
    return {"sample_id": sid, "speaker": speaker, "duration_s": dur, "text": text}


def test_prefers_6_to_12_s_closest_to_9_s_per_speaker():
    rows = [row("a1", "x", 18.4), row("a2", "x", 7.0), row("a3", "x", 10.0), row("a4", "x", 25.0),
            row("b1", "y", 11.5), row("b2", "y", 6.5)]
    got = pick_reference(rows)
    assert got["x"]["sample_id"] == "a3"   # 1.0 s from 9 s beats 2.0 s; 18.4 and 25 s are out of range
    assert got["y"]["sample_id"] == "b1"   # 2.5 s from 9 s each: tie broken by sample_id


def test_long_median_clip_is_not_picked():
    # v5-like: most clips 15-30 s; the old median rule picked an 18 s clip that F5 cuts to 12 s
    rows = [row(f"s{i}", "Farhan", d) for i, d in enumerate([16.0, 18.4, 20.0, 22.0, 28.0, 8.5])]
    assert pick_reference(rows)["Farhan"]["sample_id"] == "s5"


def test_text_must_end_a_sentence():
    rows = [row("a", "x", 9.0, "বাক্য শেষ হয়নি"), row("b", "x", 11.0, "শেষ হয়েছে?"),
            row("c", "x", 9.1, "ইংরেজি বাক্য. ")]   # a pace like a's: this test is about the sentence end
    assert pick_reference(rows)["x"]["sample_id"] == "c"
    assert pick_reference([row("a", "x", 9.0, "নেই"), row("b", "x", 7.0, "শেষ!")])["x"]["sample_id"] == "b"


def test_tts_text_is_checked_before_text():
    rows = [{"sample_id": "a", "speaker": "x", "duration_s": 9.0, "text": "শেষ।", "tts_text": "শেষ নয়"},
            row("b", "x", 7.0)]
    assert pick_reference(rows)["x"]["sample_id"] == "b"


def test_tail_silence_filters_candidates_in_order():
    rows = [row("a", "x", 9.0), row("b", "x", 8.0), row("c", "x", 11.9)]
    tails = {"a": 0.05, "b": 0.4, "c": 0.5}
    seen = []

    def tail(r):
        seen.append(r["sample_id"])
        return tails[r["sample_id"]]

    assert pick_reference(rows, tail_s=tail)["x"]["sample_id"] == "b"
    assert seen == ["a", "b"]  # stops at the first clip that ends in a pause


def test_no_clip_passes_tail_falls_back_to_best_by_length(capsys):
    rows = [row("a", "x", 10.0), row("b", "x", 9.0)]
    assert pick_reference(rows, tail_s=lambda r: 0.0)["x"]["sample_id"] == "b"
    assert "warning" in capsys.readouterr().err


def test_no_clip_in_range_falls_back_to_one_f5_will_not_cut(capsys):
    rows = [row("a", "x", 3.0), row("b", "x", 14.0), row("c", "x", 9.0, "শেষ নয়"), row("d", "x", 5.0)]
    assert pick_reference(rows)["x"]["sample_id"] == "c"  # 9 s but no sentence end: still the best fallback
    err = capsys.readouterr().err
    assert "warning" in err and "x" in err
    assert pick_reference([row("a", "x", 3.0), row("b", "x", 14.0)])["x"]["sample_id"] == "a"  # not the 14 s clip


def test_all_clips_too_long_falls_back_to_shortest():
    rows = [row("a", "x", 25.0), row("b", "x", 15.0), row("c", "x", 18.0)]
    assert pick_reference(rows)["x"]["sample_id"] == "b"


def test_default_speaker_and_missing_text():
    got = pick_reference([{"sample_id": "s", "duration_s": 1.0}])
    assert list(got) == ["default"] and got["default"]["sample_id"] == "s"



# --- pace (UTF-8 bytes of text per second): 2026-12-09 ---
def paced(sid, speaker, dur, bps):
    """A row whose text is a sentence of about bps*dur UTF-8 bytes (Bangla letters are 3 bytes)."""
    n = max(1, round(bps * dur / 3) - 1)
    return row(sid, speaker, dur, "ক" * n + "।")


def test_slow_clip_loses_to_one_at_normal_pace():
    # the old rule picked the clip nearest 9 s even when it was spoken slowly (Farhan: 0.63x his median pace)
    rows = [paced(f"n{i}", "x", 14.0, 45) for i in range(5)] + [paced("slow", "x", 9.0, 29), paced("ok", "x", 8.0, 48)]
    assert pick_reference(rows)["x"]["sample_id"] == "ok"


def test_rushed_clip_loses_too():
    rows = [paced(f"n{i}", "x", 14.0, 40) for i in range(5)] + [paced("fast", "x", 9.0, 60), paced("ok", "x", 7.0, 44)]
    assert pick_reference(rows)["x"]["sample_id"] == "ok"   # 60 is 1.5x the median 40; 44 is 1.1x


def test_without_a_clip_at_normal_pace_length_decides():
    rows = [paced(f"n{i}", "x", 14.0, 40) for i in range(5)] + [paced("a", "x", 9.0, 25), paced("b", "x", 7.0, 25)]
    assert pick_reference(rows)["x"]["sample_id"] == "a"


def test_pace_band_is_tried_before_tail_fallbacks():
    rows = [paced(f"n{i}", "x", 14.0, 40) for i in range(5)] + [
        paced("slow", "x", 9.0, 25), paced("ok1", "x", 8.0, 44), paced("ok2", "x", 11.0, 44)]
    seen = []
    tails = {"ok1": 0.1, "ok2": 0.5, "slow": 0.5}

    def tail(r):
        seen.append(r["sample_id"]); return tails[r["sample_id"]]
    assert pick_reference(rows, tail_s=tail)["x"]["sample_id"] == "ok2"
    assert seen == ["ok1", "ok2"]



def test_speaker_pace_is_the_median_bytes_per_voiced_second():
    from app.core.tts_refs import speaker_pace

    rows = [{"speaker": "a", "text": "abcd", "v": 2.0}, {"speaker": "a", "text": "abcdef", "v": 2.0},
            {"speaker": "a", "text": "abcdefgh", "v": 2.0}, {"speaker": "b", "text": "আ", "v": 1.0},
            {"speaker": "b", "text": "আআ", "v": 0.5}, {"speaker": "c", "text": "", "v": 3.0}]
    assert speaker_pace(rows, lambda r: r["v"]) == {"a": {"bytes_per_s": 3.0, "clips": 3},
                                                   "b": {"bytes_per_s": 3.0, "clips": 1}}


def test_pace_round_trips_next_to_the_reference(tmp_path):
    from app.core.tts_refs import pace_path, read_pace, write_pace

    wav = tmp_path / "Farhan(premium).wav"
    assert read_pace(wav) is None
    write_pace(wav, "Farhan(premium)", {"bytes_per_s": 46.5, "clips": 553})
    assert pace_path(wav).name == "Farhan(premium).pace.json"
    assert read_pace(wav) == 46.5


def test_unreadable_or_bad_pace_reads_as_none(tmp_path):
    from app.core.tts_refs import pace_path, read_pace

    wav = tmp_path / "x.wav"
    for body in ("not json", "[]", '{"bytes_per_s": 0}', '{"bytes_per_s": "fast"}'):
        pace_path(wav).write_text(body, encoding="utf-8")
        assert read_pace(wav) is None
