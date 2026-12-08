from ytds.pipeline.ttscheck import MISMATCH_CER, tts_cer


def test_threshold_pinned():
    assert MISMATCH_CER == 0.15


def test_tts_cer_unifies_digits():
    assert tts_cer("মোট ২৪৫০ টাকা।", "মোট 2450 টাকা") == 0.0


def test_tts_cer_ignores_punct_and_case():
    assert tts_cer("CityPack আছে।", "citypack আছে") == 0.0


def test_tts_cer_counts_skipped_words():
    assert tts_cer("আমি আজ বাজারে যাব।", "আমি যাব") > 0.15


def test_tts_cer_empty_source_does_not_divide_by_zero():
    assert tts_cer("", "") == 0.0
    assert tts_cer("।", "আছে") > 0.0


def test_tts_cer_ignores_zero_width_joiners():
    assert tts_cer("ক্\u200dষ", "ক্ষ") == 0.0
    assert tts_cer("ক্\u200cষ", "ক্ষ") == 0.0


def test_tts_cer_compares_nfc_forms():
    assert tts_cer("\u09df", "\u09af\u09bc") == 0.0  # precomposed vs ya + nukta
