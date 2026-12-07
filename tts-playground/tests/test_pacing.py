from pacing import COMMA_PAUSE_S, END_PAUSE_S, pause_after


def test_sentence_end_gets_the_end_pause():
    assert pause_after("আপনি কেমন আছেন, আমি ভালো আছি।") == END_PAUSE_S
    assert pause_after("আপনি কী ধরনের পাঞ্জাবি কিনতে চান?") == END_PAUSE_S
    assert pause_after("Price is 1,200 taka today. ") == END_PAUSE_S
    assert pause_after('তিনি বললেন, "ঠিক আছে।"') == END_PAUSE_S


def test_fragment_gets_the_comma_pause():
    assert pause_after("আমাদের কাছে মেনস কটন পাঞ্জাবি আছে যা") == COMMA_PAUSE_S
    assert pause_after("দাম ১,২০০ টাকা,") == COMMA_PAUSE_S
