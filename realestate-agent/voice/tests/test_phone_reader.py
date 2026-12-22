import numpy as np
import pytest

from revoice.phone_reader import UNCLEAR, PhoneReader, digit_words, may_be_phone, read_number, vote, with_number

AUDIO = np.zeros(16000, np.float32)


@pytest.mark.parametrize("text,number", [
    ("শূন্য এক সাত এক দুই তিন চার পাঁচ ছয় সাত আট", "01712345678"),
    ("জিরো ওয়ান সেভেন ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন এইট", "01712345678"),
    ("০১৭১২৩৪৫৬৭৮", "01712345678"),
    ("০১৭১২ ৩৪৫ ৬৭৮", "01712345678"),
    ("01712-345678", "01712345678"),
    ("Amar naam Rohim Uddin, number 01712345678 6, 7, 8.", "01712345678"),
    ("জিরো ওয়ান সেভেন ডাবল ওয়ান টু থ্রি ফোর ফাইভ সিক্স সেভেন", "01711234567"),
    ("শূন্য এক ছয় দুই আট এক নই চারার দুই এক", "01628194821"),   # "চার আট" run together, আট heard as আর
    ("আমার নাম সাগর আর ফোন নমবোর হলো সুন্ন এক তিন আট ছয সুন্ন নয এক তিন নয সুন্ন", "01386091390"),
])
def test_reads_a_number_however_it_was_transcribed(text, number):
    assert read_number(text)[0] == number


@pytest.mark.parametrize("text", [
    "শূন্য এক আট এক দুই তিন চার পাঁচ ছয় সাত",           # one digit missing
    "০১৮১২৩৪৫৬৭", "০১৭১২৩৪৫৬৭৮৯",                       # 10 and 12 digits
    "০২৭১২৩৪৫৬৭৮",                                      # not a mobile number
    "আমার বাজেট ২৫ হাজার টাকা", "", "হ্যাঁ বুক করেন",
])
def test_never_makes_up_a_number(text):
    assert read_number(text)[0] is None


def test_vote_prefers_agreement_then_the_closest():
    assert vote([("a", 0.1), ("b", 0.0), ("a", 0.12)]) == "a"
    assert vote([("a", 0.1), ("b", 0.0)]) == "b" and vote([(None, 9.0)]) is None


def test_only_turns_that_sound_like_a_number_are_read_again():
    assert digit_words("শূন্য এক আট এক") == 4 and digit_words("আমার বাজেট ২৫ হাজার") == 2
    assert not may_be_phone("আমার বাজেট ২৫ হাজার টাকা", awaiting=False)
    assert not may_be_phone("হ্যাঁ ঠিক আছে", awaiting=True)
    assert may_be_phone("আমার নাম রহিম উদ্দিন সেভেন এইট", awaiting=True)
    assert may_be_phone("ফোন নম্বর হলো ১০৭০১ ১৩৯", awaiting=False)


def test_the_words_before_the_number_are_kept():
    assert with_number("আমার নাম সাগর আর ফোন নম্বর হলো ১০৭০১ ১৩৯", "01701391398") \
        == "আমার নাম সাগর আর ফোন নম্বর হলো 01701391398"
    assert with_number("শূন্য ১ ৮ ২", "01812345678") == "01812345678"
    assert with_number("নাম সুমন ফোন জিরো ওয়ান এইটওয়ান ২৩৩৫৬৭০", "01812335670") == "নাম সুমন ফোন 01812335670"


def test_fix_replaces_a_garbled_number_and_leaves_other_turns_alone():
    asked = []
    reader = PhoneReader([lambda audio: asked.append(1) or "শূন্য এক সাত শূন্য এক তিন নয় এক তিন নয় আট",
                          lambda audio: "nonsense"])
    assert reader.fix("আমার ফোন নম্বর ১০৭০১ ১৩৯", AUDIO, False) == "আমার ফোন নম্বর 01701391398"
    assert reader.fix("মিরপুরে বাসা দেখান", AUDIO, True) == "মিরপুরে বাসা দেখান" and len(asked) == 1
    assert reader.fix("নম্বর ১২৩", None, True) == "নম্বর ১২৩"   # no audio to read again


def test_a_failing_model_does_not_lose_the_turn():
    def broken(audio):
        raise RuntimeError("CUDA")
    assert PhoneReader([broken]).fix("নম্বর ১২৩৪", AUDIO, True) == "নম্বর ১২৩৪"


def test_a_number_nobody_could_read_does_not_reach_the_booking():
    reader = PhoneReader([lambda audio: "শূন্য এক আট এক দুই তিন চার পাঁচ ছয় সাত"])   # ten digits
    assert reader.fix("নাম সুমন ফোন জিরো ওয়ান এইটওয়ান ২৩৩৫৬৭০", AUDIO, True) == f"নাম সুমন ফোন {UNCLEAR}"
    assert reader.fix("ফোন ১২", AUDIO, True) == "ফোন ১২"


def test_digits_run_together_still_belong_to_the_number():
    assert digit_words("সাতাট") == 2 and digit_words("আমার নাম সুমন") == 0
    assert read_number("শূন্য একাটেক, দুই, তিন, চার, পাঁচ ছয় সাতাট।")[0] == "01812345678"


@pytest.mark.parametrize("heard, number", [
    ("শূন্য একাট এক দুই, তিন, চার, পাঁচ, ছয় সাতাৎ।", "01812345678"),
    ("শূন্য একসাথ শূন্য এক, দিন নয় এক দিন নয়েট।", "01701391398"),
])
def test_soft_and_final_t_sounds(heard, number):
    assert read_number(heard)[0] == number
