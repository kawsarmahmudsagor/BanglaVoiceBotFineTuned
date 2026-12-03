import pytest

from ytds.config import Thresholds
from ytds.pipeline.select import ab_cer, pick, score, select_clip

TH = Thresholds()
GOOD = "আমার সোনার বাংলা আমি তোমায় ভালোবাসি"  # 30 chars: 3.0 s -> 10 cps
OTHER = "তুমি কোথায় যাচ্ছ আজকে সকালে"


def test_broken_scores_zero():
    assert score("", 3.0, TH) == 0.0


def test_clean_text_scores_one():
    assert score(GOOD, 3.0, TH) == pytest.approx(1.0)


def test_repeat_penalty():
    text = "না " * 4 + "আমি আজ বাজারে যাব"
    th = Thresholds(max_word_repeat=99)
    assert score(text, 2.0, th) == pytest.approx(1.0 - 0.1 * 2 - min(0.3, 0.02 * 0))  # cps 10, run 4


def test_rate_penalty_capped():
    th = Thresholds(max_chars_per_s=100)
    n = len(GOOD.replace(" ", ""))
    assert score(GOOD, 1.0, th) == pytest.approx(1.0 - 0.02 * (n - 20))  # below the cap
    assert score(GOOD, 0.5, th) == pytest.approx(1.0 - 0.3)              # capped


def test_b_penalties():
    assert score(GOOD, 3.0, TH, {"max_compression": 2.5, "retry_failed": True}) == pytest.approx(0.5)
    assert score(GOOD, 3.0, TH, {"max_compression": 2.0, "retry_failed": False}) == pytest.approx(1.0)


def test_tie_goes_to_a():
    assert pick(0.87, 0.90, TH) == "a"
    assert pick(0.90, 0.87, TH) == "a"
    assert pick(0.80, 0.95, TH) == "a"  # a 0.15 edge is not enough (default tie_margin 0.3)
    assert pick(0.60, 0.95, TH) == "b"
    assert pick(0.0, 0.5, TH) == "b"  # broken A loses


def test_ab_cer():
    assert ab_cer("", " । ") == 0.0
    assert ab_cer(GOOD, "") == 1.0
    assert ab_cer(GOOD, GOOD + "।") == 0.0


def _rows(a, b):
    return [{"text_a": a, "text_b": b, "a_compression": 1.5, "a_retry_failed": False, "broken": 0}]


def test_whisper_stats_penalise_model_a():
    rows = [{"text_a": GOOD, "text_b": GOOD, "a_compression": 2.5, "a_retry_failed": True, "broken": 0}]
    r = select_clip(rows, 3.0, TH)
    assert r["score_a"] == pytest.approx(0.5) and r["score_b"] == pytest.approx(1.0)
    assert r["text_pick"] == "b"  # 0.5 below B: more than tie_margin


def test_select_clip_disagree_flag():
    r = select_clip(_rows(GOOD, OTHER), 3.0, TH)
    assert r["flag"] == "disagree" and r["status"] == "needs_review" and r["drop_reason"] is None
    assert r["cer"] > 0.25


def test_select_clip_both_broken_dropped():
    r = select_clip(_rows("", ""), 3.0, TH)
    assert r["status"] == "dropped" and r["drop_reason"] == "bad_stt" and r["flag"] is None


def test_select_clip_agree_still_needs_review():
    r = select_clip(_rows(GOOD, GOOD) + _rows(OTHER, OTHER), 6.0, TH)
    assert r["status"] == "needs_review" and r["text_pick"] == "a" and r["flag"] is None
    assert r["text_a"] == GOOD + " " + OTHER


def test_default_margin_keeps_a_over_a_small_plausibility_edge():
    from ytds.config import Thresholds
    from ytds.pipeline.select import pick
    th = Thresholds()
    assert pick(0.8, 0.9, th) == "a"
    assert pick(0.6, 0.95, th) == "b"  # B still wins when A is clearly worse


def test_all_elevenlabs_rows_no_compare():
    rows = [{"text_a": GOOD, "text_b": None, "stt_source": "elevenlabs"},
            {"text_a": OTHER, "text_b": None, "stt_source": "elevenlabs"}]
    r = select_clip(rows, 6.0, TH)
    assert (r["cer"], r["score_b"], r["text_b"], r["text_pick"], r["flag"]) == (None, None, None, "a", None)
    assert r["text_a"] == GOOD + " " + OTHER and r["score_a"] > 0 and r["status"] == "needs_review"
    bad = select_clip([{"text_a": "", "text_b": None, "stt_source": "elevenlabs"}], 3.0, TH)
    assert (bad["status"], bad["drop_reason"]) == ("dropped", "bad_stt")


def test_mixed_clip_b_side_keeps_scribe_text():
    """B wins in a clip that mixes ElevenLabs and local pieces: the Scribe text must stay in text_b."""
    rows = [{"text_a": GOOD, "text_b": None, "stt_source": "elevenlabs"},
            {"text_a": "না " * 12, "text_b": OTHER, "stt_source": None, "a_compression": 3.0, "a_retry_failed": 1}]
    r = select_clip(rows, 6.0, TH)
    assert r["text_b"] == GOOD + " " + OTHER
    assert r["text_pick"] == "b"
