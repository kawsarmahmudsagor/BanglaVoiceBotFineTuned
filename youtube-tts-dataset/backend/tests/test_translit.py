"""English words in Latin letters (ElevenLabs Scribe) written in Bangla script by the LLM, with a guard."""
from ytds.llm import LlmUnavailable
from ytds.pipeline.translit import has_latin, transliterate_texts

MAP = {"Facebook": "ফেসবুক", "Marketing": "মার্কেটিং", "Course-এ": "কোর্সে", "Hello": "হ্যালো"}


def _conv(line):
    return " ".join(MAP.get(w.rstrip("।"), w.rstrip("।")) + ("।" if w.endswith("।") else "") for w in line.split())


class FakeLlm:
    def __init__(self, fn=None):
        self.calls, self.fn = [], fn

    def chat(self, system, user):
        self.calls.append(user)
        if self.fn:
            return self.fn(user)
        return "\n".join(_conv(line) for line in user.split("\n"))


def test_has_latin():
    assert has_latin("আমাদের Facebook পেজ") and not has_latin("আমাদের ফেসবুক পেজ।")


def test_batch_converts_only_latin_pieces():
    llm = FakeLlm()
    texts = ["আমাদের Facebook Marketing।", "সবাইকে স্বাগতম।", "Hello সবাইকে।"]
    out = transliterate_texts(texts, llm)
    assert out == [("আমাদের ফেসবুক মার্কেটিং।", False), ("সবাইকে স্বাগতম।", False), ("হ্যালো সবাইকে।", False)]
    assert len(llm.calls) == 1 and "সবাইকে স্বাগতম" not in llm.calls[0]  # Bangla-only pieces are not sent


def test_guard_rejects_changed_bangla_words():
    llm = FakeLlm(lambda u: u.replace("Facebook", "ফেসবুক").replace("আমাদের", "তোমাদের"))
    assert transliterate_texts(["আমাদের Facebook।"], llm) == [("আমাদের Facebook।", True)]


def test_guard_rejects_leftover_latin_and_changed_sentence_marks():
    keep = FakeLlm(lambda u: u)
    assert transliterate_texts(["আমাদের Facebook।"], keep) == [("আমাদের Facebook।", True)]
    stop = FakeLlm(lambda u: u.replace("Facebook।", "ফেসবুক"))
    assert transliterate_texts(["আমাদের Facebook।"], stop) == [("আমাদের Facebook।", True)]


def test_line_mismatch_falls_back_to_one_piece_per_call():
    def fn(u):
        lines = [_conv(x) for x in u.split("\n")]
        return " ".join(lines) if len(lines) > 1 else lines[0]  # joins the lines of a batch
    llm = FakeLlm(fn)
    out = transliterate_texts(["আমাদের Facebook।", "Hello সবাইকে।"], llm)
    assert out == [("আমাদের ফেসবুক।", False), ("হ্যালো সবাইকে।", False)]
    assert len(llm.calls) == 3


def test_llm_down_keeps_scribe_text():
    def down(u):
        raise LlmUnavailable("down")
    assert transliterate_texts(["আমাদের Facebook।"], FakeLlm(down)) == [("আমাদের Facebook।", True)]
