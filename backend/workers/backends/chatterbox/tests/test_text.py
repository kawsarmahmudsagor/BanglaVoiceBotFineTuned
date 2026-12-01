from pathlib import Path

from mlops_backend.text import TEXT_FN_VERSION, chatterbox_text, oov_chars, vocab_chars

from app.core.text import bn_normalize

DATA = Path(__file__).parent / "data"


def test_version_is_int():
    assert TEXT_FN_VERSION == 1


def test_taka_sign_written_out():
    out = chatterbox_text("৫০ ৳")
    assert "টাকা" in out
    assert "৳" not in out


def test_same_as_bn_normalize_otherwise():
    text = "আমি  ভাত খাই।"
    assert chatterbox_text(text) == bn_normalize(text, mode="tts")


def test_oov_reports_sorted_unique():
    vocab = frozenset({"আ", "ম", "ি"})
    assert oov_chars("আমি ৳৳ x", vocab) == ["x", "৳"]


def test_latin_words_are_in_vocab():
    vocab = vocab_chars(DATA / "tokenizer_excerpt.json")
    assert oov_chars(chatterbox_text("রান করার গতি ছিল অত্যন্ত fast."), vocab) == []
