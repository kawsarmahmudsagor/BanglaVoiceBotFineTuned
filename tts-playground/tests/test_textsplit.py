from textsplit import split


def test_split_danda_and_marks():
    assert split("আমি ভাত খাই। তুমি কি খাও? দারুণ!") == ["আমি ভাত খাই।", "তুমি কি খাও?", "দারুণ!"]


def test_split_dot_needs_space():
    assert split("দাম ৩.৫ টাকা. পরে দেখা হবে") == ["দাম ৩.৫ টাকা.", "পরে দেখা হবে"]


def test_split_newlines_and_empties():
    assert split("এক\n\n দুই ।  ") == ["এক", "দুই ।"]


def test_split_no_terminator():
    assert split("শুধু একটি বাক্য") == ["শুধু একটি বাক্য"]


def test_split_stacked_terminators():
    assert split("কী?! হ্যাঁ, ঠিক আছে") == ["কী?!", "হ্যাঁ, ঠিক আছে"]
    assert split("শেষ।। নতুন") == ["শেষ।।", "নতুন"]


def test_split_closing_quote_stays():
    assert split('সে বলল "আসো।" তারপর গেল') == ['সে বলল "আসো।"', "তারপর গেল"]
    assert split("(সে এল।) পরে") == ["(সে এল।)", "পরে"]


def test_split_never_punctuation_only():
    for t in ["কী?! ঠিক", 'বলো "না!" "হ্যাঁ।"', "ওহ... আচ্ছা"]:
        assert all(any(c.isalnum() for c in s) for s in split(t)), split(t)


def test_split_blank():
    assert split("  \n ") == []


def test_split_closing_check_is_its_own_piece():
    assert split("ফ্ল্যাটটি দেখতে কাল সকাল দশটার ভিউয়িং, সব ঠিক আছে তো?") == [
        "ফ্ল্যাটটি দেখতে কাল সকাল দশটার ভিউয়িং,", "সব ঠিক আছে তো?"]
    assert split("জি, ঠিক আছে তো?") == ["জি, ঠিক আছে তো?"]
    assert split("আপনার জন্য সব ঠিক করা আছে, আসবেন তো?") == ["আপনার জন্য সব ঠিক করা আছে, আসবেন তো?"]
