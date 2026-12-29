import pytest

from worker_f5 import resolve_f5


def test_export_dir(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x")
    (tmp_path / "vocab.txt").write_text("a\n", encoding="utf-8")
    assert resolve_f5(str(tmp_path)) == (str(tmp_path / "model.safetensors"), str(tmp_path / "vocab.txt"))


def test_final_dir(tmp_path):
    (tmp_path / "model_last.pt").write_bytes(b"x")
    (tmp_path / "vocab.txt").write_text("a\n", encoding="utf-8")
    assert resolve_f5(str(tmp_path)) == (str(tmp_path / "model_last.pt"), str(tmp_path / "vocab.txt"))


def test_export_wins_over_pt(tmp_path):
    for name in ("model.safetensors", "model_last.pt", "vocab.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert resolve_f5(str(tmp_path))[0].endswith("model.safetensors")


def test_missing_path_is_hub_id(tmp_path):
    assert resolve_f5(str(tmp_path / "nope")) is None
    assert resolve_f5("ai4bharat/IndicF5") is None


def test_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError) as exc:
        resolve_f5(str(tmp_path))
    assert str(exc.value) == (
        f"no F5 weights (model.safetensors or model_last.pt) with vocab.txt in {tmp_path}")


def test_weights_without_vocab_raises(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError):
        resolve_f5(str(tmp_path))


def test_speak_sentence_is_one_call_then_its_pause():
    import numpy as np
    from pacing import COMMA_PAUSE_S, END_PAUSE_S
    from worker_f5 import speak_sentence

    said, chunks = [], []

    def synth_one(text):
        said.append(text)
        return np.ones(100, dtype=np.float32)

    speak_sentence(" স্মল, মিডিয়াম, লার্জ এবং এক্সএল সাইজে পাওয়া যায়। ", synth_one, 1000, chunks.append)
    speak_sentence("আমাদের কাছে মেনস কটন পাঞ্জাবি আছে যা", synth_one, 1000, chunks.append)
    assert said == ["স্মল, মিডিয়াম, লার্জ এবং এক্সএল সাইজে পাওয়া যায়।", "আমাদের কাছে মেনস কটন পাঞ্জাবি আছে যা"]
    assert [len(c) for c in chunks] == [100 + int(END_PAUSE_S * 1000), 100 + int(COMMA_PAUSE_S * 1000)]
    assert all(c.dtype == np.float32 for c in chunks)
    assert not chunks[0][100:].any() and chunks[0][:100].all()


def test_speak_sentence_blank_text_emits_nothing():
    from worker_f5 import speak_sentence

    chunks = []
    speak_sentence("   ", lambda t: None, 1000, chunks.append)
    assert chunks == []


def test_trim_head_keeps_short_lead_before_speech():
    import numpy as np
    from worker_f5 import EDGE_KEEP_S, trim_head

    sr = 1000
    wave = np.concatenate([np.zeros(700, dtype=np.float32), np.ones(500, dtype=np.float32)])
    out = trim_head(wave, sr)
    assert len(out) == 500 + int(EDGE_KEEP_S * sr)
    assert out[-500:].all()


def test_trim_head_leaves_speech_from_the_start_and_silence_alone():
    import numpy as np
    from worker_f5 import trim_head

    speech = np.ones(300, dtype=np.float32)
    assert len(trim_head(speech, 1000)) == 300
    silent = np.zeros(300, dtype=np.float32)
    assert len(trim_head(silent, 1000)) == 300


def test_speak_sentence_trims_the_lead():
    import numpy as np
    from pacing import END_PAUSE_S
    from worker_f5 import EDGE_KEEP_S, speak_sentence

    chunks = []
    lead_then_speech = np.concatenate([np.zeros(700, dtype=np.float32), np.ones(100, dtype=np.float32)])
    speak_sentence("আপনি কেমন আছেন, আমি ভালো আছি।", lambda t: lead_then_speech, 1000, chunks.append)
    assert len(chunks) == 1 and len(chunks[0]) == int(EDGE_KEEP_S * 1000) + 100 + int(END_PAUSE_S * 1000)



def _ref(tmp_path, seconds, sr=1000):
    import numpy as np
    import soundfile as sf

    p = tmp_path / "ref.wav"
    sf.write(str(p), np.zeros(int(seconds * sr), dtype="float32"), sr)
    return str(p)


def test_pace_speed_matches_the_speakers_real_pace(tmp_path):
    from worker_f5 import pace_speed

    ref = _ref(tmp_path, 2.0)  # 100 bytes in 2 s = 50 bytes/s
    assert pace_speed(ref, "a" * 100, 45.0) == pytest.approx(0.9)
    assert pace_speed(ref, "a" * 100, 50.0) == pytest.approx(1.0)


def test_pace_speed_without_a_target_or_reference_keeps_the_old_default(tmp_path):
    from worker_f5 import PACE_SPEED, pace_speed

    ref = _ref(tmp_path, 2.0)
    assert pace_speed(ref, "a" * 100, None) == PACE_SPEED
    assert pace_speed(str(tmp_path / "missing.wav"), "a" * 100, 45.0) == PACE_SPEED
    assert pace_speed(ref, "", 45.0) == PACE_SPEED


def test_pace_speed_is_clamped(tmp_path):
    from worker_f5 import SPEED_RANGE, pace_speed

    ref = _ref(tmp_path, 2.0)
    assert pace_speed(ref, "a" * 100, 5.0) == SPEED_RANGE[0]
    assert pace_speed(ref, "a" * 100, 500.0) == SPEED_RANGE[1]


def test_fast_is_on_by_default_on_cuda_only():
    from worker_f5 import fast_enabled

    assert fast_enabled("cuda", {}) is True
    assert fast_enabled("cuda:0", {"F5_FAST": "1"}) is True
    assert fast_enabled("cpu", {}) is False


@pytest.mark.parametrize("value", ["0", "false", "OFF", "no"])
def test_fast_can_be_turned_off(value):
    from worker_f5 import fast_enabled

    assert fast_enabled("cuda", {"F5_FAST": value}) is False


def test_fast_transformer_is_a_half_copy_and_keeps_the_cfm_in_fp32():
    torch = pytest.importorskip("torch")
    from worker_f5 import fast_transformer

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)
            self.cleared = 0

        def forward(self, x):
            return self.lin(x)

        def clear_cache(self):
            self.cleared += 1

    class Cfm(torch.nn.Module):  # f5_tts CFM reads next(self.parameters()).dtype for the ODE state and timesteps
        def __init__(self):
            super().__init__()
            self.transformer = Backbone()

    model = Cfm()
    slow = model.transformer
    fast = fast_transformer(slow, dtype=torch.bfloat16, compile=False)
    assert slow.lin.weight.dtype == torch.float32          # the fp32 path stays as it was
    assert fast.module.lin.weight.dtype == torch.bfloat16
    model.transformer = fast
    assert next(model.parameters()).dtype == torch.float32
    out = model.transformer(torch.ones(2, 4))
    assert out.dtype == torch.float32 and out.shape == (2, 4)
    torch.testing.assert_close(out, slow(torch.ones(2, 4)), atol=0.05, rtol=0.05)
    model.transformer.clear_cache()
    assert fast.module.cleared == 1 and slow.cleared == 0


def test_comma_pieces():
    from worker_f5 import comma_pieces

    assert comma_pieces("এক হাজার বর্গো ফুট, লিফট, পার্কিং ও গ্যাস লাইনসহ; আরও বড় আছে।") == [
        "এক হাজার বর্গো ফুট,", "লিফট,", "পার্কিং ও গ্যাস লাইনসহ।", "আরও বড় আছে।"]
    assert comma_pieces("জি, একটু দেখছি।") == ["জি, একটু দেখছি।"]
    assert comma_pieces("আচ্ছা, না") == ["আচ্ছা,", "না"]
    assert comma_pieces("দাম ২৫,০০০ টাকা।") == ["দাম ২৫,০০০ টাকা।"]


def test_speak_sentence_in_pieces_pauses_after_each():
    import numpy as np

    from pacing import COMMA_PAUSE_S, END_PAUSE_S
    from worker_f5 import speak_sentence

    said, chunks = [], []

    def synth_one(text):
        said.append(text)
        return np.ones(100, dtype=np.float32)

    speak_sentence("লিফট আছে, পার্কিং আছে।", synth_one, 1000, chunks.append, pieces=True)
    assert said == ["লিফট আছে,", "পার্কিং আছে।"]
    assert [len(c) for c in chunks] == [100 + int(COMMA_PAUSE_S * 1000), 100 + int(END_PAUSE_S * 1000)]


def test_pieces_are_off_unless_asked_for():
    from worker_f5 import pieces_enabled

    assert not pieces_enabled({}) and not pieces_enabled({"F5_COMMA_PIECES": "0"})
    assert pieces_enabled({"F5_COMMA_PIECES": "1"})
