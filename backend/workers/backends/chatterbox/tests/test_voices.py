"""Built-in voices: one Conditionals file per speaker reference (fake model; no GPU, no kit)."""
from mlops_backend.voices import write_voices


class FakeConds:
    def __init__(self, src):
        self.src = src

    def save(self, fpath):
        fpath.write_text(self.src, encoding="utf-8")


class FakeModel:
    def __init__(self, bad=()):
        self.calls, self.bad, self.conds = [], set(bad), None

    def prepare_conditionals(self, wav_fpath, exaggeration=0.5):
        self.calls.append((wav_fpath, exaggeration))
        if any(wav_fpath.endswith(b) for b in self.bad):
            raise RuntimeError("unreadable")
        self.conds = FakeConds(wav_fpath)


def _refs(out, *names):
    (out / "refs").mkdir(parents=True)
    for n in names:
        (out / "refs" / f"{n}.wav").write_bytes(b"w")
        (out / "refs" / f"{n}.txt").write_text("t", encoding="utf-8")


def test_one_voice_per_reference(tmp_path):
    _refs(tmp_path, "Sonya", "Farhan(premium)")
    m = FakeModel()
    assert write_voices(m, tmp_path) == ["Farhan(premium)", "Sonya"]
    assert (tmp_path / "voices" / "Sonya.pt").read_text(encoding="utf-8").endswith("Sonya.wav")
    assert (tmp_path / "voices" / "Farhan(premium).pt").is_file()
    assert [e for _, e in m.calls] == [0.5, 0.5]


def test_unreadable_reference_is_skipped(tmp_path, capsys):
    _refs(tmp_path, "a", "b")
    assert write_voices(FakeModel(bad=["a.wav"]), tmp_path) == ["b"]
    assert not (tmp_path / "voices" / "a.pt").exists() and (tmp_path / "voices" / "b.pt").is_file()
    assert "a.wav" in capsys.readouterr().out


def test_no_refs_no_voices(tmp_path):
    assert write_voices(FakeModel(), tmp_path) == []
    assert not (tmp_path / "voices").exists()
