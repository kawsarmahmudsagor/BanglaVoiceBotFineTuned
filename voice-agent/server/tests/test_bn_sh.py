from voicebot.bn.sh_respell import respell_sh, respell_words, wants_sh


def test_word_respelled_only_as_a_whole_word():
    # Sonya dropped the final o of নির্দিষ্ট ("nirdisht") in a long sentence (2026-12-11); নির্দিষ্টো is said right.
    assert respell_words("কোনো নির্দিষ্ট পণ্য।") == "কোনো নির্দিষ্টো পণ্য।"
    assert respell_words("নির্দিষ্ট।") == "নির্দিষ্টো।"
    assert respell_words("নির্দিষ্টভাবে বলুন।") == "নির্দিষ্টভাবে বলুন।"
    assert respell_words("আমি ভাত খাই।") == "আমি ভাত খাই।"


def test_lone_sa_becomes_sha():
    assert respell_sh("সাহায্য সেটির সমস্যা সাতশো") == "শাহায্য শেটির শমস্যা শাতশো"


def test_sa_in_a_cluster_is_kept():
    for word in ("স্কুল", "স্টক", "বিস্তারিত", "স্পেশাল", "অবশ্যই"):
        assert respell_sh(word) == word


def test_sa_ending_a_cluster_is_kept():
    # ক্স: the hasant comes before স. Respelled as ক্শ, Lina said ইলেকট্রনিক্স as "electronik-sho" (2026-12-11).
    for word in ("ইলেকট্রনিক্স", "বক্স", "ট্যাক্স", "এক্সট্রা"):
        assert respell_sh(word) == word
    assert respell_sh("ইলেকট্রনিক্স পণ্য সম্পর্কে জিজ্ঞাসা করুন।") == "ইলেকট্রনিক্স পণ্য শম্পর্কে জিজ্ঞাশা করুন।"


def test_sentence_with_both():
    assert respell_sh("স্কুলের সামনে সব আছে।") == "স্কুলের শামনে শব আছে।"


def test_text_without_sa_is_unchanged():
    assert respell_sh("আমি ভাত খাই।") == "আমি ভাত খাই।"


def test_voice_matched_by_name_before_the_brackets():
    voices = ("Farhan", "Lina")
    assert wants_sh("Lina", voices) and wants_sh("Lina(take2)", voices) and wants_sh("Farhan(premium)", voices)
    assert wants_sh("lina", voices)
    assert not wants_sh("Sonya(support)", voices) and not wants_sh("Sonya", voices)
    assert not wants_sh("", voices) and not wants_sh("Lina", ())
