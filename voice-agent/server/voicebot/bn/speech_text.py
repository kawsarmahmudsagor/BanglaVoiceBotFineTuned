"""Bangla text rewriting for TTS (VoiceSession tts_text_hook), used by the voice agent and the real-estate agent.

Ported from the old LiveKit agent's speech_numbers / speech_words, Bangla only and synchronous: the hook
receives whole sentence or clause units, so no streaming hold-back is needed. Numbers become Bangla words
(amounts as লাখ/কোটি/হাজার), phone numbers and English addresses are said digit by digit in English words
written in Bangla script, and words the voice mispronounces are respelt. Only the TTS input changes; the
transcript keeps the original text.
"""

import itertools
import re

from app.core.text import number_to_bangla_words

# Bengali vowel signs and marks aren't \w, so \b can't end a word after them.
_WORD_END = r"(?![\wঀ-৿])"
_BN_CHAR = "ঀ-৿"

# Bangla ordinal suffixes: ১ম, ২য় (য় as one code point or two), ৪র্থ, ৬ষ্ঠ.
_BN_ORD_SUFFIX = "ম|য়|য়|র্থ|ষ্ঠ"

_TOKEN_RE = re.compile(
    # phone-like, read out digit by digit: an international prefix; "880…" without its "+"; a
    # leading-zero local number, unbroken or split by spaces/dashes (up to 11 digits so a number after
    # it stays a number); a mobile number missing its leading zero; or dash-separated groups
    r"(?P<phone>\+\d[\d\- ]*\d"
    r"|(?<![\d,.])[8৮]{2}[0০](?:[\- ]?\d){10}(?!\d)"
    r"|(?<![\d,.])[0০]\d(?:[\- ]?\d){4,9}(?!\d)"
    r"|(?<![\d,.])[0০]\d{5,}(?!\d)"
    r"|(?<![\d,.])[1১][3-9৩-৯]\d{8}(?!\d)"
    r"|(?<![\d,.])\d{2,5}(?:-\d{2,5}){2,}(?!\d))"
    r"|(?<![\d,.:])(?P<hour>\d{1,2}):(?P<minute>\d{2})(?![\d:])"
    r"|(?<![\d,.])(?P<num>\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!\d)"
    rf"(?:(?P<ord>st|nd|rd|th)(?![A-Za-z])|(?P<bn_ord>{_BN_ORD_SUFFIX}){_WORD_END})?"
)

# "৳25,000" / "৳25 lakh" -> "25,000 টাকা" / "25 lakh টাকা": the amount is spoken first, the currency after.
_TAKA_RE = re.compile(
    r"৳\s*(?P<amount>(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?)"
    rf"(?P<unit>\s*(?:lakh|crore|লাখ|কোটি|হাজার){_WORD_END})?",
    re.I,
)

# "106 lakh" -> "1 crore 6 lakh": crore from 100 lakh up.
_LAKH_RE = re.compile(
    rf"(?<![\d,.])(?P<lakh>\d+(?:\.\d+)?)\s*(?P<unit>lakh|লাখ|লক্ষ){_WORD_END}", re.I
)
_CRORE_WORD = {"lakh": "crore", "লাখ": "কোটি", "লক্ষ": "কোটি"}

_LABEL = r"(?<![A-Za-z])[A-Z][A-Za-z]*\.?"
# A number right after a capitalised English word is part of something written in English (an address,
# "Sector 7") and is said in English. Not one starting with 0 (a phone number) or over 4 digits; a
# 4-digit one is a postcode, said digit by digit.
_LABELLED_NUMBER_RE = re.compile(
    rf"(?P<label>{_LABEL}\s+)(?P<num>[1-9১-৯][0-9০-৯]{{0,3}})"
    r"(?![0-9০-৯]|[,.:][0-9০-৯]|[A-Za-zঀ-৿])"
)

# "10%" -> "10 পার্সেন্ট" (ASCII, full-width and Arabic percent signs).
_PERCENT_RE = re.compile(r"\s*[%％٪]")

_BN_ORDINALS = {
    1: "প্রথম", 2: "দ্বিতীয়", 3: "তৃতীয়", 4: "চতুর্থ", 5: "পঞ্চম",
    6: "ষষ্ঠ", 7: "সপ্তম", 8: "অষ্টম", 9: "নবম", 10: "দশম",
}  # fmt: skip

_DIGIT_WORDS = "zero one two three four five six seven eight nine".split()
_EN_BELOW_20 = _DIGIT_WORDS + ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen "
                               "nineteen").split()
_EN_TENS = ["", "", *"twenty thirty forty fifty sixty seventy eighty ninety".split()]
_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_RUN_WORDS = {1: "{}", 2: "double {}", 3: "triple {}"}

# English number words in Bangla script: the voice reads Latin-letter English the Bangla way, so a phone
# number or an English address is handed over in Bangla script, said in English.
_ENGLISH_IN_BENGALI = {
    "zero": "জিরো", "one": "ওয়ান", "two": "টু", "three": "থ্রি", "four": "ফোর",
    "five": "ফাইভ", "six": "সিক্স", "seven": "সেভেন", "eight": "এইট", "nine": "নাইন",
    "ten": "টেন", "eleven": "ইলেভেন", "twelve": "টুয়েলভ", "thirteen": "থার্টিন",
    "fourteen": "ফোরটিন", "fifteen": "ফিফটিন", "sixteen": "সিক্সটিন",
    "seventeen": "সেভেনটিন", "eighteen": "এইটিন", "nineteen": "নাইনটিন",
    "twenty": "টুয়েন্টি", "thirty": "থার্টি", "forty": "ফোর্টি", "fifty": "ফিফটি",
    "sixty": "সিক্সটি", "seventy": "সেভেন্টি", "eighty": "এইটি", "ninety": "নাইন্টি",
    "hundred": "হান্ড্রেড", "thousand": "থাউজেন্ড", "and": "অ্যান্ড",
    "double": "ডাবল", "triple": "ট্রিপল", "plus": "প্লাস",
}  # fmt: skip

# Old or rare number words -> the usual ones: the LLM writes some teens the old way (ষোল), which the voice says without
# the last "o", and ৫২ as বাহান্ন. For every voice.
_RESPELLINGS = {"এগার": "এগারো", "পনের": "পনেরো", "ষোল": "ষোলো", "সতের": "সতেরো", "আঠার": "আঠারো",
                "পঁইত্রিশ": "পঁয়ত্রিশ", "সাতত্রিশ": "সাঁইত্রিশ", "চৌচল্লিশ": "চুয়াল্লিশ", "বাহান্ন": "বায়ান্ন",
                "ছিষট্টি": "ছেষট্টি"}
# Numbers spelt here as the voice has been getting them (number_to_bangla_words writes ঊনত্রিশ and আঠাশ).
_NUMBER_FORMS = {"আঠাশ": "আটাশ", "ঊনত্রিশ": "উনত্রিশ", "ঊনচল্লিশ": "উনচল্লিশ", "ঊনপঞ্চাশ": "উনপঞ্চাশ", "ঊনষাট": "উনষাট",
                 "ঊনসত্তর": "উনসত্তর", "ঊনআশি": "উনআশি", "ঊননব্বই": "উননব্বই"}
_RESPELL_RE = re.compile(
    rf"(?<![{_BN_CHAR}])({'|'.join(map(re.escape, _RESPELLINGS))})(?![{_BN_CHAR}])"
)
# ---------- respellings for IndicF5 only (for_f5) ----------
# Found by ear and by measuring on the F5 voices; Chatterbox and CosyVoice say these words worse with them (user,
# 2026-12-31).

# Without the hasanta F5 says কোন ("which") as "kono" and নিশ্চিত as "nishchito". A respelt word must stand alone, so
# "যেকোন" or "কোনটা" are left as they are.
_F5_WORDS = {"কোন": "কোন্", "নিশ্চিত": "নিশ্চিত্"}
_F5_WORD_RE = re.compile(rf"(?<![{_BN_CHAR}])({'|'.join(map(re.escape, _F5_WORDS))})(?![{_BN_CHAR}])")
# দেখে ("having seen") is said "dækhe" in some sentences (an open vowel, as in দেখেন). An invisible non-joiner after দে
# keeps it "dekhe" in all of them; দেখি, দেখেছি and দেখেই are said right as they are.
_DEKHE_RE = re.compile(rf"(?<![{_BN_CHAR}])দেখে(?![{_BN_CHAR}])")
# "option" with an ending (অপশনগুলো, অপশনের) is said "oposhon" unless the প is marked as having no vowel.
_OPTION_RE = re.compile(rf"(?<![{_BN_CHAR}])অপশন")
# বর্গফুট is said "borgfut", so the "o" is spelt out. As one word: "বর্গো ফুট" got a pause of up to 0.2 s in the middle.
_SQFT_RE = re.compile(rf"(?<![{_BN_CHAR}])বর্গ\s?ফুট")
# সহ ("with") joined to a word ending in ন (গ্যাস লাইনসহ) is said "choho" in some takes; with শ it is "shoho" in all.
# After other sounds (পার্কিংসহ) it is right as it is.
_N_SAHO_RE = re.compile(rf"(?<=ন)সহ(?![{_BN_CHAR}])")

# An ending written with a hyphen ("সেক্টর তিন-এ", "লিস্টিং-এ") loses its "e" or gets a gap before it in most takes; joined
# the way it is said ("তিনে", "লিস্টিংয়ে") it is mostly right. Letter names keep the hyphen: "এ-তে" is not "এতে" ("in this").
_ENDING_RE = re.compile(rf"(?<![{_BN_CHAR}-])([{_BN_CHAR}]+)[-‐‑–](এর|এ|তে|র|কে)(?![{_BN_CHAR}-])")
_LETTER_NAMES = set("এ বি সি ডি ই এফ জি এইচ আই জে কে এল এম এন ও পি কিউ আর এস টি ইউ ভি এক্স ওয়াই জেড".split())


def _join_ending(match: re.Match[str]) -> str:
    word, ending = match.groups()
    if word in _LETTER_NAMES:
        return match.group(0)
    last = word[-1]
    if ending in ("তে", "র", "কে"):
        return word + ending
    if "ক" <= last <= "হ" or last in "ড়ঢ়য়ৎ়":   # a consonant takes the vowel sign
        return word + ("ে" if ending == "এ" else "ের")
    if last in "ইউংঃঁ":
        return word + ("য়ে" if ending == "এ" else "য়ের")
    if ending == "এর":
        return word + "র"
    return word + ("য়" if last == "া" else "তে")


# The LLM sometimes leaves out the space after a comma, and the voice then runs over it. Not inside a number.
_TIGHT_COMMA_RE = re.compile(r",(?=[^\s\d,\"'”’)\]])")


def _digit_runs(digits: str) -> str:
    """Digits in English words, repeats grouped the way a number is said aloud: "001" -> "double zero one".
    Longer runs split into triples, ending on a double rather than a lone digit."""
    out: list[str] = []
    for digit, group in itertools.groupby(digits):
        word = _DIGIT_WORDS[int(digit)]
        n = len(list(group))
        while n:
            take = 2 if n == 4 else min(n, 3)
            out.append(_RUN_WORDS[take].format(word))
            n -= take
    return " ".join(out)


def _speak_phone(raw: str) -> str:
    """A phone number as said in Bangladesh: a mobile number's "zero one" and operator digit one by one,
    then the rest with doubles and triples. "+880 17…" is said as the local "017…"."""
    digits = re.sub(r"[^0-9]", "", raw.translate(_TO_ASCII_DIGITS))
    bd_mobile = digits.startswith("8801") and len(digits) == 13
    if raw.lstrip().startswith("+") and not bd_mobile:
        return "plus " + _digit_runs(digits)
    if bd_mobile:
        digits = "0" + digits[3:]
    if len(digits) == 11 and digits.startswith("01"):
        prefix = " ".join(_DIGIT_WORDS[int(d)] for d in digits[:3])
        return f"{prefix} {_digit_runs(digits[3:])}"
    return _digit_runs(digits)


def _english_in_bengali(words: str) -> str:
    return " ".join(_ENGLISH_IN_BENGALI.get(w, w) for w in re.split(r"[\s-]+", words))


def _bn_words(number: int | str) -> str:
    """A number in Bangla words; decimals digit by digit, without closing zeros ("12.05", "2.50" as 2.5)."""
    whole, _, decimals = str(number).translate(_TO_ASCII_DIGITS).partition(".")
    words = " ".join(_NUMBER_FORMS.get(w, w) for w in number_to_bangla_words(int(whole)).split(" "))
    if decimals := decimals.rstrip("0"):
        words += " দশমিক " + " ".join(number_to_bangla_words(int(d)) for d in decimals)
    return words


def _en_words(n: int) -> str:
    """1 to 999 in English words."""
    if n < 20:
        return _EN_BELOW_20[n]
    if n < 100:
        return _EN_TENS[n // 10] + (f" {_EN_BELOW_20[n % 10]}" if n % 10 else "")
    return f"{_EN_BELOW_20[n // 100]} hundred" + (f" and {_en_words(n % 100)}" if n % 100 else "")


def _replace_token(match: re.Match[str]) -> str:
    if phone := match.group("phone"):
        return _english_in_bengali(_speak_phone(phone))

    if match.group("hour"):
        hour = _bn_words(int(match.group("hour")))
        minute = int(match.group("minute"))
        return hour if minute == 0 else f"{hour} {_bn_words(minute)}"

    raw = match.group("num").replace(",", "")
    if bn_ord := match.group("bn_ord"):
        if "." not in raw and int(raw) in _BN_ORDINALS:
            return _BN_ORDINALS[int(raw)]
        return _bn_words(raw) + bn_ord
    # Bangla has no "2nd": say the plain number.
    return _bn_words(raw)


def _lakh_as_crore(match: re.Match[str]) -> str:
    lakh = float(match.group("lakh"))
    if lakh < 100:
        return match.group(0)
    unit = match.group("unit")
    crore, rest = divmod(lakh, 100)
    out = f"{crore:.0f} {_CRORE_WORD[unit.lower()]}"
    rest = round(rest, 2)
    return f"{out} {rest:g} {unit}" if rest else out


def _labelled_number_in_english(match: re.Match[str]) -> str:
    digits = match.group("num").translate(_TO_ASCII_DIGITS)
    if len(digits) == 4:
        words = " ".join(_DIGIT_WORDS[int(d)] for d in digits)
    else:
        words = _en_words(int(digits))
    return match.group("label") + _english_in_bengali(words)


# "সেক্টর ছয়-এ": even joined ("ছয়ে") the "e" is lost after some numbers (5, 6, 9), so it is said "ছয় নম্বর সেক্টরে".
_SECTOR_NUMBERS = {_bn_words(n) for n in range(1, 100)}
_SECTOR_RE = re.compile(rf"(?<![{_BN_CHAR}])সেক্টর ([{_BN_CHAR}]+)[-‐‑–](?:এ|তে)(?![{_BN_CHAR}-])")


def _number_before_sector(match: re.Match[str]) -> str:
    number = match.group(1)
    return f"{number} নম্বর সেক্টরে" if number in _SECTOR_NUMBERS else match.group(0)


def to_speech(text: str) -> str:
    """Rewrites one sentence/clause of Bangla text for the TTS voice. Pure and fast."""
    text = _LABELLED_NUMBER_RE.sub(_labelled_number_in_english, text)
    text = _TAKA_RE.sub(r"\g<amount>\g<unit> টাকা", text).replace("৳", "টাকা")
    text = _LAKH_RE.sub(_lakh_as_crore, text)
    text = _PERCENT_RE.sub(" পার্সেন্ট", text)
    text = _TOKEN_RE.sub(_replace_token, text)
    text = _TIGHT_COMMA_RE.sub(", ", text)
    return _RESPELL_RE.sub(lambda m: _RESPELLINGS[m.group(1)], text)


def for_f5(text: str) -> str:
    """to_speech's text with the words IndicF5 says wrong respelt for it. Not for any other voice model: the TTS engine
    calls this for its F5 models (voicebot.bn.tts_worker)."""
    text = _SECTOR_RE.sub(_number_before_sector, text)
    text = _ENDING_RE.sub(_join_ending, text)
    text = _SQFT_RE.sub("বর্গোফুট", text)
    text = _N_SAHO_RE.sub("শহ", text)
    text = _OPTION_RE.sub("অপ্শন", text)
    text = _DEKHE_RE.sub("দে\u200cখে", text)
    return _F5_WORD_RE.sub(lambda m: _F5_WORDS[m.group(1)], text)
