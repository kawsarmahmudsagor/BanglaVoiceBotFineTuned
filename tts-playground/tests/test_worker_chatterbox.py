import numpy as np
import pytest

import worker_chatterbox as wc
from worker_chatterbox import BUILTIN_VOICE, WEIGHTS, ChatterboxHandler, resolve_chatterbox


def _complete(d):
    for f in WEIGHTS:
        (d / f).write_text("x", encoding="utf-8")
    return d


def test_complete_dir(tmp_path):
    assert resolve_chatterbox(str(_complete(tmp_path))) == str(tmp_path)


def test_incomplete_dir_raises(tmp_path):
    (tmp_path / "t3_cfg.safetensors").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        resolve_chatterbox(str(tmp_path))
    assert str(exc.value) == ("not a complete Chatterbox checkpoint dir (missing s3gen.safetensors, ve.safetensors, "
                              f"tokenizer.json): {tmp_path}")


def test_missing_path_is_hub_id(tmp_path):
    assert resolve_chatterbox(str(tmp_path / "nope")) is None
    assert resolve_chatterbox("BosonLab/chatterbox-bangla") is None


class FakeWav:
    def __init__(self, n):
        self.a = np.full(n, 0.25, dtype=np.float32)

    def squeeze(self, _dim):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class FakeTTS:
    instances: list = []

    def __init__(self, path, device, builtin):
        self.path, self.device, self.sr = path, device, 24000
        self.conds = builtin
        self.prepared: list[str] = []
        self.generated: list[tuple] = []

    @classmethod
    def from_local(cls, path, device):
        obj = cls(path, device, "BUILTIN" if cls.has_builtin else None)
        cls.instances.append(obj)
        return obj

    has_builtin = True

    def prepare_conditionals(self, wav, exaggeration):
        self.prepared.append(wav)
        self.conds = f"conds:{wav}"

    def generate(self, text, exaggeration, cfg_weight, temperature):
        self.generated.append((text, self.conds, exaggeration, cfg_weight, temperature))
        return FakeWav(480)


@pytest.fixture
def handler(monkeypatch):
    calls = {"seed": [], "download": []}
    monkeypatch.setattr(wc, "_free_gpu", lambda: None)
    monkeypatch.setattr(wc, "_gpu_name", lambda: "fake-gpu")
    monkeypatch.setattr(wc, "_seed", calls["seed"].append)
    monkeypatch.setattr(wc, "_download", lambda ckpt: calls["download"].append(ckpt) or f"/hf/{ckpt}")
    FakeTTS.has_builtin = True
    h = ChatterboxHandler(tts_class=FakeTTS, text_fn=lambda t: t)
    h.calls = calls
    return h


def synth(h, ref_wav, seed=0):
    out = []
    h.synth("আমি বাংলায় কথা বলি।", ref_wav, "ignored", seed, 32, out.append)
    return out


def test_load_hub_id_downloads(handler):
    info = handler.load("BosonLab/chatterbox-bangla", "cuda")
    assert info == {"sample_rate": 24000, "device": "cuda", "gpu": "fake-gpu"}
    assert handler.calls["download"] == ["BosonLab/chatterbox-bangla"]
    assert handler._model.path == "/hf/BosonLab/chatterbox-bangla"


def test_load_local_dir_does_not_download(handler, tmp_path):
    handler.load(str(_complete(tmp_path)), "cpu")
    assert handler.calls["download"] == [] and handler._model.path == str(tmp_path)


def test_synth_emits_one_chunk_with_demo_defaults(handler):
    handler.load("BosonLab/chatterbox-bangla", "cuda")
    out = synth(handler, "/refs/a.wav", seed=7)
    assert len(out) == 1 and out[0].shape == (480,)
    assert handler._model.generated[0][2:] == (0.5, 0.5, 0.8)
    assert handler.calls["seed"] == [7]


def test_synth_normalizes_text(monkeypatch):
    monkeypatch.setattr(wc, "_free_gpu", lambda: None)
    monkeypatch.setattr(wc, "_gpu_name", lambda: "fake-gpu")
    monkeypatch.setattr(wc, "_seed", lambda s: None)
    monkeypatch.setattr(wc, "_download", lambda ckpt: f"/hf/{ckpt}")
    h = ChatterboxHandler(tts_class=FakeTTS, text_fn=lambda t: "N:" + t)
    h.load("BosonLab/chatterbox-bangla", "cuda")
    synth(h, "/refs/a.wav")
    assert h._model.generated[-1][0] == "N:আমি বাংলায় কথা বলি।"


def test_conditionals_computed_once_per_clip(handler):
    handler.load("BosonLab/chatterbox-bangla", "cuda")
    synth(handler, "/refs/a.wav")
    synth(handler, "/refs/a.wav")
    synth(handler, "/refs/b.wav")
    assert handler._model.prepared == ["/refs/a.wav", "/refs/b.wav"]


def test_builtin_voice_after_a_clip(handler):
    handler.load("BosonLab/chatterbox-bangla", "cuda")
    synth(handler, "/refs/a.wav")
    synth(handler, "")
    synth(handler, "/refs/a.wav")  # back to the clip: its conditionals are computed again
    m = handler._model
    assert [g[1] for g in m.generated] == ["conds:/refs/a.wav", "BUILTIN", "conds:/refs/a.wav"]
    assert m.prepared == ["/refs/a.wav", "/refs/a.wav"]


def test_no_builtin_voice_is_an_error(handler):
    FakeTTS.has_builtin = False
    handler.load("BosonLab/chatterbox-bangla", "cuda")
    with pytest.raises(ValueError, match=f"no built-in voice \\({BUILTIN_VOICE}\\)"):
        synth(handler, "")


def test_reload_resets_cached_conditionals(handler):
    handler.load("BosonLab/chatterbox-bangla", "cuda")
    synth(handler, "/refs/a.wav")
    handler.load("BosonLab/chatterbox-bangla", "cuda")
    synth(handler, "/refs/a.wav")
    assert handler._model.prepared == ["/refs/a.wav"]  # the new model computed them itself


# ---- built-in voices: voices/<speaker>.pt (Conditionals saved by the export) ----------------------------------------

def test_model_voice_pt_loads_saved_conds_without_preparing(monkeypatch):
    monkeypatch.setattr(wc, "_free_gpu", lambda: None)
    monkeypatch.setattr(wc, "_gpu_name", lambda: "fake-gpu")
    monkeypatch.setattr(wc, "_seed", lambda s: None)
    monkeypatch.setattr(wc, "_download", lambda ckpt: f"/hf/{ckpt}")
    loads = []
    h = ChatterboxHandler(tts_class=FakeTTS, text_fn=lambda t: t,
                          conds_loader=lambda path, device: loads.append((path, device)) or f"saved:{path}")
    h.load("BosonLab/chatterbox-bangla", "cuda")
    synth(h, "/run/voices/Sonya.pt")
    synth(h, "/run/voices/Sonya.pt")
    m = h._model
    assert m.prepared == [] and loads == [("/run/voices/Sonya.pt", "cuda")]   # loaded once, cached
    assert [g[1] for g in m.generated] == ["saved:/run/voices/Sonya.pt"] * 2
    synth(h, "/refs/a.wav")                                                     # back to a clip: prepared again
    synth(h, "/run/voices/Farhan.pt")
    assert m.prepared == ["/refs/a.wav"]
    assert [g[1] for g in m.generated][2:] == ["conds:/refs/a.wav", "saved:/run/voices/Farhan.pt"]
    synth(h, "/refs/a.wav")                                                     # the clip again after a .pt voice
    assert m.prepared == ["/refs/a.wav", "/refs/a.wav"]


# ---- a sentence is spoken on from a real clip of the voice -------------------------------------------------------------

def _clip(path, seconds, text="আগের কথা।"):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
    path.with_suffix(".txt").write_text(text, encoding="utf-8")
    return str(path)


def test_lead_clip_of_a_reference_and_of_a_built_in_voice(tmp_path):
    wav = _clip(tmp_path / "refs" / "Sonya.wav", 9)
    assert wc.lead_clip(wav, " আমার কথা। ") == (wav, "আমার কথা।")
    assert wc.lead_clip(str(tmp_path / "voices" / "Sonya.pt"), "") == (wav, "আগের কথা।")


def test_no_lead_clip_without_text_or_with_a_wrong_length(tmp_path):
    assert wc.lead_clip(_clip(tmp_path / "a.wav", 9), "") is None
    assert wc.lead_clip(_clip(tmp_path / "short.wav", 2), "কথা") is None      # training leaves its first 3 s out
    assert wc.lead_clip(_clip(tmp_path / "long.wav", 30), "কথা") is None
    assert wc.lead_clip(str(tmp_path / "missing.wav"), "কথা") is None
    assert wc.lead_clip(str(tmp_path / "voices" / "Nobody.pt"), "") is None
    assert wc.lead_clip("", "") is None


def test_synth_continues_from_the_voices_clip(monkeypatch, tmp_path):
    for name, value in (("_free_gpu", lambda: None), ("_gpu_name", lambda: "g"), ("_seed", lambda s: None),
                        ("_download", lambda ckpt: ckpt)):
        monkeypatch.setattr(wc, name, value)
    read, spoken = [], []
    h = ChatterboxHandler(tts_class=FakeTTS, text_fn=lambda t: "N:" + t, conds_loader=lambda path, device: "saved",
                          tokens_fn=lambda model, wav: read.append(wav) or "tokens",
                          speak_fn=lambda model, *a: spoken.append((model.conds, *a)) or [0.0] * 5)
    h.load("BosonLab/chatterbox-bangla", "cuda")
    wav = _clip(tmp_path / "refs" / "Sonya.wav", 9)
    pt = str(tmp_path / "voices" / "Sonya.pt")
    assert synth(h, pt)[0].shape == (5,) and synth(h, pt)[0].dtype == np.float32
    assert spoken == [("saved", "N:আমি বাংলায় কথা বলি।", "N:আগের কথা।", "tokens")] * 2
    assert read == [wav] and h._model.generated == []          # the clip is read once
    synth(h, str(tmp_path / "voices" / "Nobody.pt"))              # no clip to continue from: the old way
    assert len(h._model.generated) == 1 and len(spoken) == 2


def test_the_length_limit_leaves_room_for_slow_speech():
    assert wc.max_tokens("ঠিক আছে।") > 25 * 3 and wc.max_tokens("ক" * 120) == 25 * 22
    assert wc.min_tokens("জি।") == 10 and wc.min_tokens("ক" * 120) == 120
