"""Eval phase: sentence splitting, the synthesizer's reference/conditioning/generation behaviour, the baseline key
(fake TTS; no GPU, no kit)."""
import pytest

torch = pytest.importorskip("torch")

from app.core.contract import read_config  # noqa: E402

from mlops_backend import eval as ev  # noqa: E402
from mlops_backend.code import BASE_REVISION, CODE_REVISION  # noqa: E402
from mlops_backend.text import TEXT_FN_VERSION, chatterbox_text  # noqa: E402


class FakeTTS:
    sr = 10

    def __init__(self):
        self.calls = []

    def prepare_conditionals(self, wav, exaggeration):
        self.calls.append(("prep", wav, exaggeration))

    def generate(self, text, **kw):
        self.calls.append(("gen", text, kw))
        return torch.ones(1, 5)


def _refs(tmp_path, *names):
    for n in names:
        (tmp_path / f"{n}.wav").write_bytes(b"")
    return tmp_path


def test_split_sentences_on_danda():
    assert ev.split_sentences("আমি যাই। তুমি কেমন আছ? ভালো!  শেষ") == ["আমি যাই।", "তুমি কেমন আছ?", "ভালো!", "শেষ"]
    assert ev.split_sentences("  ") == []


def test_synthesizer_uses_speaker_ref_once_and_gen_settings(tmp_path):
    refs = _refs(tmp_path, "a", "default")
    tts = FakeTTS()
    audio, sr = ev.make_synthesizer(tts, refs)("আমি যাই। তুমি এসো।", {"speaker": "a"})
    preps = [c for c in tts.calls if c[0] == "prep"]
    gens = [c for c in tts.calls if c[0] == "gen"]
    assert preps == [("prep", str(refs / "a.wav"), 0.5)]
    assert [g[1] for g in gens] == [chatterbox_text("আমি যাই।"), chatterbox_text("তুমি এসো।")]
    assert all(g[2] == ev.GEN for g in gens)
    assert sr == 10 and len(audio) == 5 + 2 + 5  # two sentences with 0.2 s of silence between


def test_synthesizer_conditions_again_only_when_ref_changes(tmp_path):
    refs = _refs(tmp_path, "a", "b")
    tts = FakeTTS()
    synth = ev.make_synthesizer(tts, refs)
    for spk in ("a", "a", "b"):
        synth("আমি।", {"speaker": spk})
    assert [c[1] for c in tts.calls if c[0] == "prep"] == [str(refs / "a.wav"), str(refs / "b.wav")]


def test_unknown_speaker_falls_back_to_first_ref(tmp_path):
    refs = _refs(tmp_path, "b", "c")
    assert ev.pick_ref(refs, "zzz") == refs / "b.wav"
    assert ev.pick_ref(_refs(tmp_path, "default"), None) == tmp_path / "default.wav"
    with pytest.raises(FileNotFoundError):
        ev.pick_ref(tmp_path / "none", "a")


def test_baseline_key_fields(run_dir):
    rd = run_dir("tts", "BosonLab/chatterbox-bangla", {})
    cfg = read_config(rd)
    assert ev.chatterbox_baseline_key(cfg, 5) == {
        "backend": "chatterbox", "base_revision": BASE_REVISION, "code_revision": CODE_REVISION, "gen": ev.GEN,
        "text_fn_version": TEXT_FN_VERSION, "seed": 0, "sentence_gap_s": 0.2, "max_samples": 5}


@pytest.mark.heavy
def test_eval_writes_audio_and_base_metrics():
    pytest.skip("VM GPU run: needs a trained final/ and prepared data (run after the train heavy test)")
