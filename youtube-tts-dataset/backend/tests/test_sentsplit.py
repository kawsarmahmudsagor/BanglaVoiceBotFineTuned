"""Split ElevenLabs pieces at a sentence mark followed by a real pause (spec 2026-12-03 sentence split)."""
from ytds.pipeline.sentsplit import split_piece

PIECE = {"idx": 7, "range_idx": 2, "start_s": 10.0, "end_s": 19.0, "stt_source": "elevenlabs"}


def W(text, s, e):
    return {"text": text, "start": s, "end": e}


def test_splits_at_mark_and_pause():
    words = [W("আমি", 10.2, 10.6), W("যাই।", 10.7, 11.2), W("তুমি", 11.7, 12.1), W("এসো।", 12.2, 18.8)]
    parts = split_piece(PIECE, words, 0.3)
    assert [(p["start_s"], p["end_s"], p["text"]) for p in parts] == [(10.0, 11.2, "আমি যাই।"),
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
    assert [(p["start_s"], p["end_s"]) for p in parts] == [(10.0, 11.0), (12.0, 19.0)]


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
