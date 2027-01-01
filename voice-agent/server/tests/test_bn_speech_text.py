import re

import pytest

from voicebot.bn.speech_text import for_f5, to_speech

_SPOKEN_017 = "zero one seven one two three four five six seven eight"
_IN_BENGALI = {
    "zero": "জিরো", "one": "ওয়ান", "two": "টু", "three": "থ্রি", "four": "ফোর",
    "five": "ফাইভ", "six": "সিক্স", "seven": "সেভেন", "eight": "এইট", "nine": "নাইন",
    "twelve": "টুয়েলভ", "double": "ডাবল", "triple": "ট্রিপল",
}  # fmt: skip


def _bn(text: str) -> str:
    return re.sub(r"[a-z]+", lambda m: _IN_BENGALI.get(m.group(), m.group()), text)


def test_phone_digits():
    out = to_speech("01711234567")
    assert not re.search(r"[0-9০-৯]", out)
    assert out == _bn("zero one seven double one two three four five six seven")


def test_lakh_amount():
    assert to_speech("২৫ লাখ টাকা") == "পঁচিশ লাখ টাকা"


def test_crore_amount():
    assert to_speech("১ কোটি ৮৩ লাখ টাকা") == "এক কোটি তিরাশি লাখ টাকা"


def test_rent_thousands():
    assert to_speech("২৫,০০০ টাকা") == "পঁচিশ হাজার টাকা"


def test_plain_text_unchanged():
    assert to_speech("আপনি কেমন আছেন?") == "আপনি কেমন আছেন?"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("দাম ২৫ লাখ টাকা", "দাম পঁচিশ লাখ টাকা"),
        ("৳২৫ লাখ", "পঁচিশ লাখ টাকা"),
        ("ভাড়া ৳25,000", "ভাড়া পঁচিশ হাজার টাকা"),
        ("ভাড়া ২২,০০০ টাকা, ১২০০ বর্গফুট", "ভাড়া বাইশ হাজার টাকা, এক হাজার দুইশো বর্গফুট"),
        ("৫০০ বর্গফুট", "পাঁচশো বর্গফুট"),
        ("১০০ টাকা", "একশো টাকা"),
        ("৯০০", "নয়শো"),
        ("৫ম তলা", "পঞ্চম তলা"),
        ("২য় তলা", "দ্বিতীয় তলা"),
        ("১০মিনিট", "দশমিনিট"),
        ("১০% ছাড়", "দশ পার্সেন্ট ছাড়"),
        ("10% discount", "দশ পার্সেন্ট discount"),
        ("৫٪ ছাড়", "পাঁচ পার্সেন্ট ছাড়"),
    ],
)
def test_bangla_numbers(text, expected):
    assert to_speech(text) == expected


def test_lakh_from_a_hundred_up_is_crore():
    assert to_speech("১০৬ লাখ টাকা") == to_speech("১ কোটি ৬ লাখ টাকা")
    assert to_speech("১৮৩ লাখ") == to_speech("১ কোটি ৮৩ লাখ")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("নম্বর ০১৭০০০০০০০০, ঠিক আছে?", "নম্বর zero one seven triple zero triple zero double zero, ঠিক আছে?"),
        ("কল করুন ০১৭০১০০১৩৯৮", "কল করুন zero one seven zero one double zero one three nine eight"),
        ("নম্বর ০১৭১২-৩৪৫৬৭৮।", f"নম্বর {_SPOKEN_017}।"),
        ("নম্বর ০১৭১২ ৩৪৫৬৭৮।", f"নম্বর {_SPOKEN_017}।"),
        ("নম্বর ০১৭ ১২৩৪ ৫৬৭৮।", f"নম্বর {_SPOKEN_017}।"),
        ("নম্বর 01712-345678।", f"নম্বর {_SPOKEN_017}।"),
        ("নম্বর ৮৮০১৭১২৩৪৫৬৭৮।", f"নম্বর {_SPOKEN_017}।"),
        ("নম্বর ৮৮০ ১৭১২-৩৪৫৬৭৮।", f"নম্বর {_SPOKEN_017}।"),
        ("নম্বর ১৭১২৩৪৫৬৭৮।", "নম্বর one seven one two three four five six seven eight।"),
        ("নম্বর ০১৭১২৩৪৫৬৭৮ ২৫ লাখ", f"নম্বর {_SPOKEN_017} পঁচিশ লাখ"),
    ],
)
def test_phone_numbers_in_bangla(text, expected):
    assert to_speech(text) == _bn(expected)


_ADDRESS_SPOKEN = "House টুয়েলভ, Road সেভেন, Gulshan ওয়ান, Dhaka ওয়ান টু ওয়ান টু"


def test_english_address_said_in_english():
    text = "আমাদের হেড অফিস House 12, Road 7, Gulshan 1, Dhaka 1212-এ এসে কথা বলতে পারেন।"
    assert to_speech(text) == f"আমাদের হেড অফিস {_ADDRESS_SPOKEN}-এ এসে কথা বলতে পারেন।"


def test_numbers_after_a_capitalised_word_need_the_word_right_before():
    assert to_speech("Gulshan-এ ৩টি ফ্ল্যাট") == "Gulshan-এ তিনটি ফ্ল্যাট"
    assert to_speech("Horizon 01711234567") == _bn(
        "Horizon zero one seven double one two three four five six seven"
    )
    assert to_speech("Banani 25,000 টাকা") == "Banani পঁচিশ হাজার টাকা"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("কোন এলাকায় খুঁজছেন?", "কোন্ এলাকায় খুঁজছেন?"),
        ("কোন?", "কোন্?"),
        ("কোনো সমস্যা নেই", "কোনো সমস্যা নেই"),
        ("যেকোন সময়", "যেকোন সময়"),
        ("কোনটা পছন্দ?", "কোনটা পছন্দ?"),
    ],
)
def test_respellings(text, expected):
    assert for_f5(to_speech(text)) == expected


@pytest.mark.parametrize("text, expected", [
    ("অপশনগুলো দেখুন, এই অপশনের ভাড়া কম।", "অপ্শনগুলো দেখুন, এই অপ্শনের ভাড়া কম।"),
    ("১৬,৫০০ টাকা", "ষোলো হাজার পাঁচশো টাকা"),
    ("১৫ বা ১৭ হাজার, ১১৬ টাকা", "পনেরো বা সতেরো হাজার, একশো ষোলো টাকা"),
    ("ষোল হাজার", "ষোলো হাজার"),
    ("ষোলো হাজার", "ষোলো হাজার"),
    ("আচ্ছা, একটু দেখে বলছি।", "আচ্ছা, একটু দে\u200cখে বলছি।"),
    ("দেখেন, আমি দেখেছি, দেখেই বুঝবেন, না দেখে নয়", "দেখেন, আমি দেখেছি, দেখেই বুঝবেন, না দে\u200cখে নয়"),
])
def test_words_the_voice_says_without_or_with_a_wrong_vowel(text, expected):
    assert for_f5(to_speech(text)) == expected


@pytest.mark.parametrize("text, expected", [
    ("৫২ লাখ টাকা", "বায়ান্ন লাখ টাকা"),
    ("৫২টি", "বায়ান্নটি"),
    ("বাহান্ন লাখ", "বায়ান্ন লাখ"),
    ("১৫২ টাকা", "একশো বায়ান্ন টাকা"),
    ("১৫টি", "পনেরোটি"),
    ("৩৫, ৩৭, ৪৪, ৬৬", "পঁয়ত্রিশ, সাঁইত্রিশ, চুয়াল্লিশ, ছেষট্টি"),
])
def test_numbers_num2words_spells_oddly(text, expected):
    assert to_speech(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("১,২০০ বর্গফুটের ফ্ল্যাট", "এক হাজার দুইশো বর্গোফুটের ফ্ল্যাট"),
    ("কত বর্গ ফুট?", "কত বর্গোফুট?"),
])
def test_square_feet_keeps_its_o(text, expected):
    assert for_f5(to_speech(text)) == expected


@pytest.mark.parametrize("text, expected", [
    ("ভিউয়িং,সব ঠিক আছে তো?", "ভিউয়িং, সব ঠিক আছে তো?"),
    ("২৫,০০০ টাকা, লিফট", "পঁচিশ হাজার টাকা, লিফট"),
])
def test_a_comma_gets_its_space(text, expected):
    assert to_speech(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("সেক্টর ৩-এ ফ্ল্যাট, সেক্টর ৭-এর দাম", "তিন নম্বর সেক্টরে ফ্ল্যাট, সেক্টর সাতের দাম"),
    ("সেক্টর ৬-এ, সেক্টর ২-এ, সেক্টর ১২-তে", "ছয় নম্বর সেক্টরে, দুই নম্বর সেক্টরে, বারো নম্বর সেক্টরে"),
    ("মিরপুর ২-এ, মিরপুর ১১-তে, সেক্টর সি-তে", "মিরপুর দুইয়ে, মিরপুর এগারোতে, সেক্টর সি-তে"),
    ("সেক্টর ১৩-এর", "সেক্টর তেরোর"),
    ("লিস্টিং-এ নেই", "লিস্টিংয়ে নেই"),
    ("ক্যাম্প–এ", "ক্যাম্পে"),
    ("এ-তে, বি-এ, দুই-তিনটা, কম-বেশি", "এ-তে, বি-এ, দুই-তিনটা, কম-বেশি"),   # letter names, pairs: as they are
])
def test_an_ending_after_a_hyphen_is_joined_for_f5_only(text, expected):
    assert for_f5(to_speech(text)) == expected
    assert ("-" in to_speech(text)) == any(c in text for c in "-")


@pytest.mark.parametrize("text, expected", [
    ("পার্কিং ও গ্যাস লাইনসহ; আরও", "পার্কিং ও গ্যাস লাইনশহ; আরও"),
    ("ব্যাকআপ ও পার্কিংসহ।", "ব্যাকআপ ও পার্কিংসহ।"),
    ("লাইন সহজে পাবেন, সহায়তা", "লাইন সহজে পাবেন, সহায়তা"),
])
def test_saho_after_n_is_not_choho(text, expected):
    assert for_f5(to_speech(text)) == expected


def test_a_zero_after_the_decimal_point_is_said():
    assert to_speech("১২.০৫ লাখ") == "বারো দশমিক শূন্য পাঁচ লাখ"
    assert to_speech("২.৫০ লাখ") == "দুই দশমিক পাঁচ লাখ"


def test_nishchit_ends_without_an_o():
    assert for_f5(to_speech("আমাদের টিম নিশ্চিত করতে পারবে।")) == "আমাদের টিম নিশ্চিত্ করতে পারবে।"
    assert for_f5(to_speech("নিশ্চিত?")) == "নিশ্চিত্?"
    assert for_f5(to_speech("নিশ্চিতভাবে")) == "নিশ্চিতভাবে"      # said with the "o"


def test_the_f5_spellings_are_not_for_every_voice():
    # Chatterbox and CosyVoice get to_speech alone: they say these words worse respelt (user, 2026-12-31).
    text = "কোন অপশন? বর্গফুট, গ্যাস লাইনসহ, দেখে নিশ্চিত করুন।"
    assert to_speech(text) == text
    assert to_speech("৫২ লাখ, ষোল হাজার") == "বায়ান্ন লাখ, ষোলো হাজার"
