from ytds.llm import LlmUnavailable
from ytds.pipeline.group import ends_sentence
from ytds.pipeline.punct import _split_back, _windows, punctuate, punctuate_in_context, words_unchanged

TEXT = "আমি ভাত খাই তুমি কি খাও"


class Llm:
    def __init__(self, out=None, exc=None):
        self.out, self.exc, self.calls = out, exc, 0

    def chat(self, system, user):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.out


def test_guard_accepts_punct_only():
    assert words_unchanged(TEXT, "আমি ভাত খাই। তুমি কি খাও?")
    assert words_unchanged(TEXT, "“আমি ভাত খাই”, তুমি কি খাও?")


def test_guard_rejects_changed_word():
    assert not words_unchanged(TEXT, "আমি ভাত খাব। তুমি কি খাও?")


def test_guard_rejects_dropped_word():
    assert not words_unchanged(TEXT, "আমি ভাত খাই। তুমি কি?")


def test_punctuate_accepts_and_flags():
    out, no_punct = punctuate(TEXT, Llm("আমি ভাত খাই। তুমি কি খাও?"))
    assert out == "আমি ভাত খাই। তুমি কি খাও?" and no_punct is False


def test_punctuate_rejected_output_returns_original():
    assert punctuate(TEXT, Llm("আমি ভাত খাব")) == (TEXT, True)


def test_punctuate_falls_back_on_unavailable():
    assert punctuate(TEXT, Llm(exc=LlmUnavailable("down"))) == (TEXT, True)


def test_punctuate_empty_skips_llm():
    llm = Llm("x")
    assert punctuate("", llm) == ("", False)
    assert punctuate("  ", llm) == ("  ", False)
    assert llm.calls == 0


class SentenceLlm:
    """Like the real LLM: a full stop after each sentence-final word it can see, and always one at the end of
    its input, whether or not the sentence is over there."""

    def __init__(self, ends, fail_if=None):
        self.ends, self.fail_if, self.inputs = set(ends), fail_if, []

    def __call__(self, text):
        self.inputs.append(text)
        if self.fail_if and self.fail_if(text):
            return text, True
        words = text.split()
        out = [w + "।" if w in self.ends else w for w in words]
        if not out[-1].endswith("।"):
            out[-1] += "।"
        return " ".join(out), False


def test_piece_alone_gets_a_false_full_stop():
    # the bug: each VAD fragment punctuated alone ends in a full stop
    llm = SentenceLlm({"খাই"})
    assert ends_sentence(llm("আমি ভাত")[0])


def test_in_context_mid_sentence_piece_end_is_not_a_sentence_end():
    llm = SentenceLlm({"খাই", "খাও"})
    out = punctuate_in_context(["আমি ভাত", "খাই তুমি", "কি খাও"], llm)
    assert out == [("আমি ভাত", False), ("খাই। তুমি", False), ("কি খাও।", False)]
    assert len(llm.inputs) == 1


def test_window_edges_do_not_end_sentences():
    texts = [f"শব্দ{i} আরও" for i in range(13)]
    llm = SentenceLlm(set())  # one sentence over all pieces: only its last piece ends it
    out = punctuate_in_context(texts, llm, size=5, edge=1)
    assert [ends_sentence(t) for t, _ in out] == [False] * 12 + [True]
    assert all(not np for _, np in out)
    assert len(llm.inputs) > 1


def test_windows_own_each_piece_once_with_context():
    for n in range(1, 30):
        ws = _windows(n, 5, 1)
        owned = [k for _, _, os_, oe in ws for k in range(os_, oe)]
        assert owned == list(range(n))
        for s, e, os_, oe in ws:
            assert e - s <= 5 and s <= os_ < oe <= e
            assert oe == e == n or e - oe == 1  # a following piece is in the window unless at the end


def test_rejected_window_retried_piece_by_piece():
    texts = ["আমি ভাত", "খাই তুমি", "কি খাও", "আমি জল", "খাই"]
    llm = SentenceLlm({"খাই", "খাও"}, fail_if=lambda t: len(t.split()) > 6)  # whole window rejected
    out = punctuate_in_context(texts, llm)
    assert all(not np for _, np in out)
    assert [ends_sentence(t) for t, _ in out] == [False, False, True, False, True]


def test_retry_with_next_piece_only():
    texts = ["আমি ভাত", "খাই ভুল", "তুমি কি", "খাও"]
    # anything holding "ভুল" is rejected: piece 2 still gets its stop decided with piece 3 as context
    llm = SentenceLlm({"ভাত", "কি"}, fail_if=lambda t: "ভুল" in t.split())
    out = punctuate_in_context(texts, llm)
    assert out == [("আমি ভাত", True), ("খাই ভুল", True), ("তুমি কি।", False), ("খাও।", False)]


def test_llm_down_keeps_text_and_flags():
    texts = ["আমি ভাত", "", "খাই"]
    out = punctuate_in_context(texts, lambda t: (t, True))
    assert out == [("আমি ভাত", True), ("", False), ("খাই", True)]


def test_split_back_lone_marks_and_mismatch():
    assert _split_back("“ আমি ভাত খাই । তুমি", [3, 1]) == ["“ আমি ভাত খাই ।", "তুমি"]
    assert _split_back("আমি ভাত", [3]) is None
    assert _split_back("আমি ভাত খাই তুমি", [3]) is None
    assert _split_back("আমি ভাত", [0, 2, 0]) == ["", "আমি ভাত", ""]


def test_progress_reaches_total():
    seen = []
    punctuate_in_context([f"শব্দ{i}" for i in range(9)], SentenceLlm(set()), lambda d, t: seen.append((d, t)))
    assert seen[-1] == (9, 9)


# --- pause markers (spec 2026-12-03)
from ytds.pipeline.punct import PAUSE_MARK, strip_pauses


def test_guard_ignores_pause_mark():
    assert words_unchanged("আমি যাই ‖ তুমি", "আমি যাই। ‖ তুমি,")


def test_strip_pauses():
    assert PAUSE_MARK == "‖"
    assert strip_pauses("আমি যাই। ‖ তুমি ‖") == "আমি যাই। তুমি"
    assert strip_pauses("যাই।‖তুমি") == "যাই। তুমি"


def test_punctuate_strips_marks():
    out = punctuate("আমি যাই ‖ তুমি এসো ‖", Llm("আমি যাই। ‖ তুমি এসো। ‖"))
    assert out == ("আমি যাই। তুমি এসো।", False)


class Rec:
    def __init__(self, reply=None):
        self.seen, self.reply = [], reply

    def __call__(self, text):
        self.seen.append(text)
        return (self.reply if self.reply is not None else text), False


TEXTS = ["আমি যাই", "তুমি এসো", "সে বসে"]


def test_in_context_inserts_marks_after_paused_pieces():
    rec = Rec()
    out = punctuate_in_context(TEXTS, rec, pauses=[True, False, True])
    assert rec.seen == ["আমি যাই ‖ তুমি এসো সে বসে ‖"]
    assert [t for t, _ in out] == TEXTS


def test_in_context_mark_glued_to_word():
    rec = Rec("আমি যাই।‖ তুমি এসো সে বসে।‖")
    out = punctuate_in_context(TEXTS, rec, pauses=[True, False, True])
    assert out == [("আমি যাই।", False), ("তুমি এসো", False), ("সে বসে।", False)]


def test_in_context_without_pauses_unchanged():
    rec = Rec()
    punctuate_in_context(TEXTS, rec)
    assert rec.seen == ["আমি যাই তুমি এসো সে বসে"]


def test_strip_pauses_keeps_mark_after_removed_pause():
    assert strip_pauses("আমি যাই ‖ । তুমি , এসো") == "আমি যাই। তুমি, এসো"


def test_punctuate_accepts_mark_glued_both_sides():
    out = punctuate("আমি যাই ‖ তুমি এসো ‖", Llm("আমি যাই।‖তুমি এসো।‖"))
    assert out == ("আমি যাই। তুমি এসো।", False)
