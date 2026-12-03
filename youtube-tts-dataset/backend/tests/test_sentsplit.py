"""Split ElevenLabs pieces at a sentence mark followed by a real pause (spec 2026-12-03 sentence split)."""
from ytds.pipeline.sentsplit import split_piece

PIECE = {"idx": 7, "range_idx": 2, "start_s": 10.0, "end_s": 19.0, "stt_source": "elevenlabs"}


def W(text, s, e):
    return {"text": text, "start": s, "end": e}


def test_splits_at_mark_and_pause():
    words = [W("আমি", 10.2, 10.6), W("যাই।", 10.7, 11.2), W("তুমি", 11.7, 12.1), W("এসো।", 12.2, 18.8)]
    parts = split_piece(PIECE, words, 0.3)
    # the 0.5 s pause: 0.2 s of it goes to the sentence's end (trailing sounds), the rest stays the gap
    assert [(p["start_s"], p["end_s"], p["text"]) for p in parts] == [(10.0, 11.398, "আমি যাই।"),
                                                                       (11.7, 19.0, "তুমি এসো।")]
    assert parts[0]["words"] == words[:2] and parts[1]["words"] == words[2:]
    assert all(p["range_idx"] == 2 and p["stt_source"] == "elevenlabs" and "idx" not in p for p in parts)


def test_short_pause_no_split():
    words = [W("আমি", 10.2, 10.6), W("যাই।", 10.7, 11.2), W("তুমি", 11.4, 12.1)]  # 0.2 s: the voice goes on
    assert [p["text"] for p in split_piece(PIECE, words, 0.3)] == ["আমি যাই। তুমি"]


def test_question_and_exclaim():
    words = [W("কেন?", 10.2, 10.6), W("বাহ!", 11.0, 11.4), W("ঠিক", 11.8, 12.0)]
    assert [p["text"] for p in split_piece(PIECE, words, 0.3)] == ["কেন?", "বাহ!", "ঠিক"]


def test_last_word_mark_no_split():
    words = [W("আমি", 10.2, 10.6), W("যাই।", 10.7, 11.2)]
    parts = split_piece(PIECE, words, 0.3)
    assert len(parts) == 1 and (parts[0]["start_s"], parts[0]["end_s"]) == (10.0, 19.0)


def test_outer_edges_kept_and_mark_inside_word_ignored():
    words = [W("১।২", 10.2, 10.6), W("যাই।", 10.7, 11.0), W("এসো", 12.0, 12.5)]
    parts = split_piece(PIECE, words, 0.3)
    assert [(p["start_s"], p["end_s"]) for p in parts] == [(10.0, 11.2), (11.95, 19.0)]


def test_idempotent():
    words = [W("আমি", 10.2, 10.6), W("যাই।", 10.7, 11.2), W("তুমি", 11.7, 12.1)]
    first = split_piece(PIECE, words, 0.3)
    again = [q for p in first for q in split_piece(p, p["words"], 0.3)]
    assert [(p["start_s"], p["end_s"], p["text"]) for p in again] == \
        [(p["start_s"], p["end_s"], p["text"]) for p in first]


def test_no_words_unchanged():
    assert split_piece(PIECE, [], 0.3) == [{k: v for k, v in PIECE.items() if k != "idx"}]
    one = [W("আমি।", 10.2, 10.6)]
    assert [p["text"] for p in split_piece(PIECE, one, 0.3)] == ["আমি।"]


def test_gap_stays_at_least_min_pause():
    words = [W("যাই।", 10.2, 11.0), W("এসো", 11.3, 11.8)]  # exactly 0.3 s: no room for padding
    a, b = split_piece(PIECE, words, 0.3)
    assert (a["end_s"], b["start_s"]) == (11.0, 11.3)


def test_words_outside_the_piece_do_not_cut():
    """Scribe hears speech VAD missed; such words go to the nearest piece and must not make a part leave it."""
    before = [W("হ্যাঁ।", 5.4, 5.8), W("আমি", 6.2, 6.5), W("যাব।", 6.6, 7.0)]
    piece = {**PIECE, "start_s": 6.0, "end_s": 10.0}
    assert [(p["start_s"], p["end_s"]) for p in split_piece(piece, before, 0.3)] == [(6.0, 10.0)]
    after = [W("আমি", 6.2, 6.5), W("যাব।", 6.6, 7.0), W("হ্যাঁ", 10.2, 10.5)]
    parts = split_piece(piece, after, 0.3)
    assert [(p["start_s"], p["end_s"]) for p in parts] == [(6.0, 10.0)]
    assert all(p["start_s"] <= p["end_s"] for p in parts)


def test_rounded_edges_still_pass_the_pause_rule():
    from ytds.pipeline.group import gaps_after
    for gap in (0.3, 0.30049, 0.3013, 0.33, 0.5, 0.551):
        words = [W("যাই।", 10.2, 11.0003), W("এসো", round(11.0003 + gap, 4), 12.0)]
        parts = split_piece(PIECE, words, 0.3)
        if len(parts) == 2:
            pieces = [{**p, "idx": i} for i, p in enumerate(parts)]
            assert gaps_after(pieces)[0] >= 0.3, gap
