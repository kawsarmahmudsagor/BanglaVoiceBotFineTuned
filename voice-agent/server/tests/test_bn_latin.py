import json
import re
import threading
import time
from types import SimpleNamespace as NS

from voicebot.bn import latin
from voicebot.bn.latin import TABLE, Transliterator, load_table, phonetic

BN_ONLY = re.compile(r"^[^A-Za-z]*$")
T = {"delivery": "ডেলিভারি", "charge": "চার্জ", "course": "কোর্স", "bike": "বাইক", "spinfit": "স্পিনফিট"}


def tr(**kw):
    return Transliterator(dict(T), **kw)


def test_bundled_table_has_the_tts_spellings_and_no_latin():
    table = load_table(TABLE)
    assert len(table) > 2000
    assert table["delivery"] == "ডেলিভারি" and table["payment"] == "পেমেন্ট" and table["cod"] == "সিওডি"
    assert all(BN_ONLY.match(v) for v in table.values())


def test_words_from_the_table_any_case():
    assert tr().convert("Delivery charge ৭০ টাকা, SpinFit ভালো।") == "ডেলিভারি চার্জ ৭০ টাকা, স্পিনফিট ভালো।"


def test_acronyms_and_single_letters_are_spelled():
    t = tr()
    assert t.convert("COD আছে, L ও XL") == "সিওডি আছে, এল ও এক্সএল"
    assert t.word("l") == "এল"


def test_bangla_suffix_after_a_hyphen_joins_the_word():
    t = tr()
    assert t.convert("bike-টা নিন") == "বাইকটা নিন"
    assert t.convert("Course-এ আছে") == "কোর্সে আছে"          # vowel suffix becomes its vowel sign
    assert t.convert("delivery-তে দিব") == "ডেলিভারিতে দিব"
    t.table["agargaon"] = "আগারগাঁও"
    assert t.convert("Agargaon-এ দিব") == "আগারগাঁওয়ে দিব"
    assert t.convert("bike-এর দাম") == "বাইকের দাম"


def test_a_full_stop_after_a_respelled_word_becomes_a_dari():
    t = tr()
    assert t.convert("একটা bike. দাম ৫০০।") == "একটা বাইক। দাম ৫০০।"
    assert t.convert("নতুন bike.") == "নতুন বাইক।"


def test_unknown_word_never_reaches_the_tts_and_is_logged(tmp_path):
    misses = tmp_path / "m.jsonl"
    t = tr(misses_path=misses)
    out = t.convert("Zara ব্র্যান্ড, zara আবার")
    assert BN_ONLY.match(out)
    lines = [json.loads(x) for x in misses.read_text(encoding="utf-8").splitlines()]
    assert [x["word"] for x in lines] == ["zara"]            # logged once


def test_phonetic_is_bangla_for_many_words():
    for w in ["zara", "mohammadpur", "sunglass", "bluetooth", "action", "yoga", "wifi", "xyz", "street", "quiz"]:
        assert BN_ONLY.match(phonetic(w)) and phonetic(w), w
    assert phonetic("zara") == "জারা"


def test_stream_holds_a_word_split_across_chunks():
    t = tr()
    chunks = ["দাম আর deli", "very char", "ge ৭০, bike", "-টা ভালো।"]
    out = list(t.stream(chunks))
    assert "".join(out) == "দাম আর ডেলিভারি চার্জ ৭০, বাইকটা ভালো।"
    assert all(BN_ONLY.match(o) for o in out)


def test_learn_keeps_only_valid_bangla(tmp_path):
    learned = tmp_path / "learned.tsv"
    t = tr(learned_path=learned, learner=lambda words: {"zara": "জারা", "aarong": "Aarong", "x": "এক্স"})
    assert t.learn(["Zara", "aarong"]) == {"zara": "জারা"}
    assert t.word("Zara") == "জারা"
    assert Transliterator(dict(T), learned_path=learned).word("zara") == "জারা"   # kept for the next start


def test_live_learning_runs_in_the_background(tmp_path):
    called = threading.Event()

    def slow(words):
        time.sleep(0.05)
        called.set()
        return {w: "জারা" for w in words}

    t = tr(learner=slow, live=True, learned_path=tmp_path / "l.tsv")
    start = time.perf_counter()
    first = t.convert("zara")
    assert time.perf_counter() - start < 0.04                # the reply did not wait for the learner
    assert called.wait(2)
    for _ in range(100):
        if t.table.get("zara"):
            break
        time.sleep(0.01)
    assert first == phonetic("zara") and t.convert("zara") == "জারা"


def test_learner_failure_keeps_speaking():
    def down(words):
        raise OSError("ollama down")
    t = tr(learner=down)
    assert t.learn(["zara"]) == {} and BN_ONLY.match(t.convert("zara"))


def test_warm_queues_unknown_shop_words(tmp_path):
    t = tr(misses_path=tmp_path / "m.jsonl")
    assert t.warm(['{"name": "SpinFit bike", "brand": "Aarong"}']) == 3      # name, brand and aarong are unknown
    assert t.warm(["SpinFit"]) == 0


def test_from_settings_off_and_on(tmp_path):
    s = NS(translit=False)
    assert latin.from_settings(s) is None
    s = NS(translit=True, translit_learn="batch", translit_model="m", ollama_url="http://x",
           translit_learned=tmp_path / "l.tsv", translit_misses=tmp_path / "m.jsonl")
    t = latin.from_settings(s)
    assert t is not None and not t.live and t.convert("delivery") == "ডেলিভারি"



def test_silent_e_softens_c_and_g():
    from voicebot.bn.latin import phonetic

    assert phonetic("reference").endswith("ন্স")
    assert phonetic("pronounce").endswith("ন্স")
    assert phonetic("change").endswith("ঞ্জ") or phonetic("change").endswith("ন্জ")


# ---------- the OpenRouter learner ----------

class _Answer:
    def __init__(self, words, cost):
        self.body = json.dumps({"usage": {"cost": cost}, "choices": [{"message": {"content": json.dumps(words)}}]})

    def read(self):
        return self.body.encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


def test_openrouter_learner_asks_the_model_and_stops_at_the_budget(monkeypatch):
    sent = []

    def urlopen(req, timeout):
        sent.append((req.full_url, req.headers["Authorization"], json.loads(req.data)))
        return _Answer({"Zara": "জারা"}, 0.03)
    monkeypatch.setattr(latin.urllib.request, "urlopen", urlopen)
    s = NS(translit_model="openai/gpt-6-luna", openrouter_api_key="k", ollama_url="http://x")
    learn = latin._learner(s, dict(T))
    assert learn(["zara"]) == {"zara": "জারা"} and learn(["zara"]) == {"zara": "জারা"}
    url, auth, body = sent[0]
    assert url.startswith("https://openrouter.ai/") and auth == "Bearer k" and body["model"] == "openai/gpt-6-luna"
    t = tr(learner=learn)
    assert t.learn(["aarong"]) == {} and len(sent) == 2      # $0.06 spent: over the budget, nothing is sent


def test_a_failed_word_is_asked_again():
    answers = [OSError("down"), {"zara": "জারা"}]

    def learner(words):
        got = answers.pop(0)
        if isinstance(got, Exception):
            raise got
        return got
    t = tr(learner=learner)
    assert t.warm(["Zara"]) == 1 and t.learn(["zara"]) == {}
    assert t.warm(["Zara"]) == 1 and t.learn(["zara"]) == {"zara": "জারা"}


def test_an_explanation_is_not_a_spelling():
    t = tr(learner=lambda words: {"zara": "জারা " * 20})
    assert t.learn(["zara"]) == {}


def test_hand_corrections_are_read_again(tmp_path):
    learned = tmp_path / "l.tsv"
    t = tr(learned_path=learned, learner=lambda words: {"zara": "যারা"})
    t.learn(["zara"])
    learned.write_text("zara\tজারা\n", encoding="utf-8")
    t.warm([])
    assert t.word("Zara") == "জারা"
