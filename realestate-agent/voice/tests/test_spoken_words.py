from voicebot.bn.latin import Transliterator

from revoice import spoken_words


def test_texts_have_the_listings_and_the_agency_but_no_customers():
    said = " ".join(spoken_words.texts())
    assert "Dhaka" in said and "Horizon" in said
    assert "@" not in said


def test_learn_queues_only_unknown_words(monkeypatch):
    monkeypatch.setattr(spoken_words, "texts", lambda: ["Road 7, Zorvexa Tower", "Dhaka"])
    asked = []
    t = Transliterator(learner=lambda words: asked.extend(words) or {"zorvexa": "জরভেক্সা"})
    spoken_words.learn(t)
    assert t._missed == {"zorvexa"}
    assert t.learn(sorted(t._missed)) == {"zorvexa": "জরভেক্সা"} and asked == ["zorvexa"]
    spoken_words.learn(None)
