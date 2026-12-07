from pacing import COMMA_PAUSE_S, END_PAUSE_S, clauses


def test_splits_at_comma_with_comma_then_end_pause():
    assert clauses("আপনি কেমন আছেন, আমি ভালো আছি।") == [
        ("আপনি কেমন আছেন,", COMMA_PAUSE_S), ("আমি ভালো আছি।", END_PAUSE_S)]


def test_sentence_without_comma_is_one_clause():
    assert clauses("আপনি কী ধরনের পাঞ্জাবি কিনতে চান?") == [("আপনি কী ধরনের পাঞ্জাবি কিনতে চান?", END_PAUSE_S)]


def test_every_comma_of_a_list_gets_a_pause():
    out = clauses("কালার অপশন হোয়াইট, ব্ল্যাক, ব্লু এবং মেরুন।")
    assert [t for t, _ in out] == ["কালার অপশন হোয়াইট,", "ব্ল্যাক,", "ব্লু এবং মেরুন।"]
    assert [p for _, p in out] == [COMMA_PAUSE_S, COMMA_PAUSE_S, END_PAUSE_S]


def test_short_leading_clause_joins_the_next():
    # "হ্যাঁ," alone is too short for F5 (it drags tiny texts out), so it stays with what follows
    assert clauses("হ্যাঁ, আমরা পাঞ্জাবি বিক্রি করি।") == [("হ্যাঁ, আমরা পাঞ্জাবি বিক্রি করি।", END_PAUSE_S)]


def test_short_trailing_clause_joins_the_previous():
    assert clauses("আমরা পাঞ্জাবি বিক্রি করি, হ্যাঁ।") == [("আমরা পাঞ্জাবি বিক্রি করি, হ্যাঁ।", END_PAUSE_S)]


def test_comma_inside_a_number_is_not_a_clause_break():
    assert clauses("দাম ১,২০০ টাকা, কাপড় সুতির।") == [("দাম ১,২০০ টাকা,", COMMA_PAUSE_S), ("কাপড় সুতির।", END_PAUSE_S)]
    assert clauses("Price is 1,200 taka today.") == [("Price is 1,200 taka today.", END_PAUSE_S)]


def test_fragment_without_terminator_ends_with_a_comma_pause():
    # RealtimeTTS cuts a long first sentence after 30 words; the cut is mid-sentence, not a sentence end
    assert clauses("আমাদের কাছে মেনস কটন পাঞ্জাবি আছে যা") == [("আমাদের কাছে মেনস কটন পাঞ্জাবি আছে যা", COMMA_PAUSE_S)]


def test_blank_text_has_no_clauses():
    assert clauses("  ") == []


def test_pauses_follow_sonya_real_speech():
    # measured 2026-12-07 on kobra-sonya@v1: pause median 0.30 s, p90 0.64 s
    assert COMMA_PAUSE_S == 0.30 and END_PAUSE_S == 0.45
