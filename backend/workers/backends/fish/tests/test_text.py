from app.core.text import bn_normalize

from mlops_backend.text import TEXT_FN_VERSION, fish_text


def test_version_is_int():
    assert TEXT_FN_VERSION == 1


def test_same_as_bn_normalize():
    text = "আমার ২৫টি বই আছে।"
    out = fish_text(text)
    assert out == bn_normalize(text, mode="tts")
    assert "২৫" not in out  # digits become words


def test_whitespace_collapsed_and_stripped():
    assert fish_text("  আমি \n\t ভাত   খাই।  ") == "আমি ভাত খাই।"


def test_empty_stays_empty():
    assert fish_text("") == ""
    assert fish_text("   ") == ""
