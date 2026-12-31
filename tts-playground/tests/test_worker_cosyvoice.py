import pytest

from worker_cosyvoice import resolve_cosyvoice


def test_complete_dir(tmp_path):
    (tmp_path / "cosyvoice3.yaml").write_text("a: 1\n", encoding="utf-8")
    assert resolve_cosyvoice(str(tmp_path)) == str(tmp_path)


def test_dir_without_yaml_raises(tmp_path):
    with pytest.raises(ValueError) as exc:
        resolve_cosyvoice(str(tmp_path))
    assert str(exc.value) == f"not a complete CosyVoice model dir (no cosyvoice3.yaml): {tmp_path}"


def test_missing_path_is_hub_id(tmp_path):
    assert resolve_cosyvoice(str(tmp_path / "nope")) is None
    assert resolve_cosyvoice("kawshikbuet17/bengali-cosyvoice3-tts") is None


class _FakeModel:
    """Upstream's streaming state: the chunk size doubles during a sentence and is not reset."""

    def __init__(self):
        import types

        self.model = types.SimpleNamespace(token_hop_len=25)
        self.added, self.calls = [], []

    def add_zero_shot_spk(self, prompt_text, prompt_wav, spk):
        self.added.append((prompt_text, prompt_wav, spk))

    def inference_zero_shot(self, text, prompt_text, prompt_wav, zero_shot_spk_id="", stream=False, text_frontend=True):
        self.calls.append((text, zero_shot_spk_id, self.model.token_hop_len, stream, text_frontend))
        self.model.token_hop_len = 100
        yield {"tts_speech": _Tensor()}


class _Tensor:
    def squeeze(self, _):
        return self

    float = cpu = lambda self: self

    def numpy(self):
        return "audio"


def test_a_voice_is_read_once_and_every_sentence_starts_with_a_small_chunk(tmp_path, monkeypatch):
    import sys
    import types

    from worker_cosyvoice import CosyVoiceHandler

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(manual_seed=lambda s: None))
    for name in ("mlops_backend", "mlops_backend.prepare"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    prep = types.ModuleType("mlops_backend.prepare.cosyvoice")
    prep.INSTRUCT = "I:"
    monkeypatch.setitem(sys.modules, "mlops_backend.prepare.cosyvoice", prep)
    sonya, lina = tmp_path / "Sonya.wav", tmp_path / "Lina.wav"
    sonya.write_bytes(b"s")
    lina.write_bytes(b"l")
    h, m, out = CosyVoiceHandler(), _FakeModel(), []
    h._model, h._hop = m, 25
    for text, wav in (("এক", sonya), ("দুই", sonya), ("তিন", lina), ("চার", sonya)):
        h.synth(text, str(wav), "সালাম", 1, 16, out.append, fast=True)
    assert m.added == [("I:সালাম", str(sonya), "ref-0"), ("I:সালাম", str(lina), "ref-1")]
    assert m.calls == [("এক", "ref-0", 25, True, False), ("দুই", "ref-0", 25, True, False),
                       ("তিন", "ref-1", 25, True, False), ("চার", "ref-0", 25, True, False)]
    assert out == ["audio"] * 4
