"""The voice reads Bangla script only: an English word without a line in voicebot's latin_bn.tsv is guessed letter by
letter ("Horizon Realty" was read "হোরিজোন রিল্টি"). Every word the agent can say from the seeded data must have one."""

import re
from pathlib import Path

import pytest

import reapp.data
from reapp.config import Settings
from voicebot.bn.latin import TABLE, Transliterator, load_table

WORD = re.compile(r"[A-Za-z]+")
TABLE_WORDS = load_table(TABLE)
#: Parts of an address or title in the data modules: the quoted, capitalised phrases.
PHRASE = re.compile(r'"((?:[A-Z][a-z]+|\d+)(?:[ ,]+(?:[A-Z][a-z]+|\d+))*)"')


def unknown(text: str) -> set[str]:
    return {w for w in WORD.findall(text) if len(w) > 1 and not (w.isupper() and len(w) <= 5) and w.lower() not in TABLE_WORDS}


def test_agency_name_and_address_are_said_right():
    fields = Settings.model_fields
    said = Transliterator().convert(f"{fields['agency_name'].default}, {fields['agency_address'].default}")
    assert said == "হরাইজন রিয়েলটি, হাউস 12, রোড 7, গুলশান 1, ঢাকা 1212"


@pytest.mark.parametrize("module", ["localities.py", "seed_properties.py", "seed_clients.py"])
def test_every_name_in_the_seeded_data_has_a_spelling(module):
    source = (Path(reapp.data.__file__).parent / module).read_text(encoding="utf-8")
    names = PHRASE.findall(source)
    assert names and unknown(" ".join(names)) == set()


def test_endings_after_a_vowel():
    assert Transliterator().convert("Avenue-এর Avenue-এ Avenue-একটি") == "এভিনিউয়ের এভিনিউয়ে এভিনিউএকটি"
