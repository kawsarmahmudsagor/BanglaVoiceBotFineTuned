import numpy as np
import pytest

from revoice.isolation import FRAME_SAMPLES, MARGIN_DB, RELEARN_TURNS, SAMPLE_RATE, NearVoice, is_soft_answer

CHUNK = 640   # the browser's 40 ms frames
CUSTOMER, NEIGHBOUR, FAR = -24.0, -42.0, -52.0


def tone(db: float, seconds: float) -> bytes:
    n = int(seconds * SAMPLE_RATE)
    return (np.where(np.arange(n) % 2, 1, -1) * 32768 * 10 ** (db / 20)).astype(np.int16).tobytes()


def hear(v: NearVoice, db: float, seconds: float = 1.0) -> tuple[bytes, int, int]:
    """Plays a sound as the session does; (what the recognizer got, start, end)."""
    pcm, start, out = tone(db, seconds), v.position(), b""
    for i in range(0, len(pcm), CHUNK * 2):
        out += v.gate(pcm[i:i + CHUNK * 2])
        v.feed(pcm[i:i + CHUNK * 2])
    return out, start, v.position()


def turn(v: NearVoice, db: float, text: str = "গুলশানে ফ্ল্যাট আছে কি না", seconds: float = 1.0) -> int | None:
    _, start, end = hear(v, db, seconds)
    return v.judge_turn(start, end, text)[0]


def loud(pcm: bytes) -> bool:
    return bool(np.any(np.frombuffer(pcm, dtype=np.int16)))


@pytest.fixture
def call():
    v = NearVoice()
    assert turn(v, CUSTOMER) == 0
    return v


def test_the_customers_level_is_the_median_of_their_turns(call):
    assert call.customer_level == pytest.approx(CUSTOMER, abs=0.2)
    for db in (-20.0, -30.0):
        assert turn(call, db) == 0
    assert call.customer_level == pytest.approx(CUSTOMER, abs=0.2)


def test_a_quieter_voice_is_ignored_and_the_customer_still_answered(call):
    for _ in range(4):
        assert turn(call, NEIGHBOUR) == 1
        assert turn(call, CUSTOMER) == 0
    assert call.customer_level == pytest.approx(CUSTOMER, abs=0.2)


def test_a_first_turn_on_a_quiet_mic_is_answered_but_a_murmur_is_not():
    assert turn(NearVoice(), -50.0) == 0
    assert turn(NearVoice(), -60.0) == 1


def test_a_soft_yes_or_no_gets_more_room(call):
    assert turn(call, CUSTOMER - MARGIN_DB - 4, "জি, ঠিক আছে।", 0.4) == 0
    assert turn(call, CUSTOMER - MARGIN_DB - 4, "ভাত খেতে আসো তাড়াতাড়ি", 0.4) == 1
    assert call.customer_level == pytest.approx(CUSTOMER, abs=0.2)   # the soft one taught nothing
    assert is_soft_answer("না") and not is_soft_answer("") and not is_soft_answer("না আমি আজ যাব না")


def test_a_customer_who_moved_away_is_let_back_in(call):
    heard = [turn(call, NEIGHBOUR) for _ in range(RELEARN_TURNS + 1)]
    assert heard == [1] * (RELEARN_TURNS - 1) + [0, 0]
    assert turn(call, CUSTOMER) == 0      # back at the mic: theirs again at once
    assert turn(call, NEIGHBOUR) == 1


def test_a_short_answer_in_a_long_pause_counts_at_the_level_it_was_said(call):
    _, start, _ = hear(call, -60.0, 0.8)
    hear(call, CUSTOMER, 0.25)
    _, _, end = hear(call, -60.0, 0.6)
    assert call.judge_turn(start, end, "বুক করেন")[0] == 0


def test_far_sound_is_silenced_before_the_recognizer_until_it_lasts(call):
    hear(call, -90.0, 0.5)   # the pause after the customer's turn
    out, *_ = hear(call, FAR, 2.0)
    assert not loud(out) and len(out) == 2 * 2 * SAMPLE_RATE
    out, *_ = hear(call, FAR, 5.0)
    assert loud(out)         # a customer far from the mic is not shut out for good


def test_the_gate_keeps_word_starts_and_endings(call):
    hear(call, -90.0, 0.5)
    onset, *_ = hear(call, FAR, 0.12)
    assert not loud(onset)
    out, *_ = hear(call, CUSTOMER, 0.2)
    assert len(out) > len(tone(CUSTOMER, 0.2)) and out.endswith(tone(CUSTOMER, 0.2))   # the soft start comes with it
    ending, *_ = hear(call, FAR, 0.2)
    assert ending == tone(FAR, 0.2)


def test_only_the_customers_level_interrupts(call):
    _, start, _ = hear(call, NEIGHBOUR, 3.0)
    assert not call.interrupts(start)
    hear(call, CUSTOMER, 0.2)
    assert not call.interrupts(start)
    hear(call, CUSTOMER, 0.2)
    assert call.interrupts(start)   # they joined in over somebody else


def test_the_greeting_takes_a_clearly_loud_voice_to_interrupt():
    v = NearVoice()
    _, start, _ = hear(v, NEIGHBOUR)
    assert not v.interrupts(start)
    _, start, _ = hear(v, CUSTOMER)
    assert v.interrupts(start)


def test_a_reset_forgets_the_customer_and_odd_frames_line_up(call):
    call.set_mode("anything")
    assert call.customer_level is None and call.position() == 0
    call.feed(bytes(2 * 100))
    assert call.position() == 0
    call.feed(bytes(2 * 100))
    assert call.position() == call.covered() == FRAME_SAMPLES
    assert call.judge_turn(0, FRAME_SAMPLES, "x") == (None, "no sound")
