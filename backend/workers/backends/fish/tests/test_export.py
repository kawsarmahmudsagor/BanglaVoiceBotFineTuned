"""fish-dir export: the merged model dir + refs/, checked before it is listed (CPU torch for model.pth)."""
import json

import pytest

torch = pytest.importorskip("torch")

from app.core.backend_kit import Reporter  # noqa: E402
from app.core.contract import read_config, read_export_manifest, write_prepared_refs  # noqa: E402

from mlops_backend import export as ex  # noqa: E402
from mlops_backend.code import MODEL_FILES  # noqa: E402

MODEL = "fishaudio/s2-pro"


def _run(run_dir, tmp_path, state=None, refs=True):
    rd = run_dir("tts", MODEL, {}, export=["fish-dir"])
    final = rd.checkpoints_dir / "final"
    final.mkdir(parents=True)
    for name in MODEL_FILES:
        (final / name).write_bytes(b"f-" + name.encode())
    torch.save(state if state is not None else {"layers.0.weight": torch.ones(2, 2, dtype=torch.bfloat16)},
               final / "model.pth")
    (final / "lora.ckpt").write_bytes(b"lora")
    (final / "init_meta.json").write_text("{}")
    (final / ".complete").write_text("")
    prep = tmp_path / "prep"
    if refs:
        (prep / "refs").mkdir(parents=True)
        (prep / "refs" / "Sonya.wav").write_bytes(b"RIFF")
        (prep / "refs" / "Sonya.txt").write_text("আমি সনিয়া।", encoding="utf-8")
    write_prepared_refs(rd, [{"role": "train", "path": str(prep), "counts": {"train": 4}}])
    return rd, read_config(rd)


def test_export_fish_dir_layout_and_manifest(run_dir, tmp_path):
    rd, cfg = _run(run_dir, tmp_path)
    assert ex.export_fish(rd, cfg, Reporter(rd)) == 0
    out = rd.export_dir / "fish-dir"
    names = {p.name for p in out.iterdir()}
    assert names == {*MODEL_FILES, "model.pth", "refs", "training_config.json"}
    assert "lora.ckpt" not in names and "init_meta.json" not in names
    for name in MODEL_FILES:
        assert (out / name).read_bytes() == b"f-" + name.encode()
    assert (out / "refs" / "Sonya.wav").read_bytes() == b"RIFF"
    assert (out / "refs" / "Sonya.txt").read_text(encoding="utf-8") == "আমি সনিয়া।"
    (art,) = read_export_manifest(rd).artifacts
    assert art.format == "fish-dir" and art.path == "fish-dir" and art.serve_with == "fish" and art.size_bytes > 0


def test_export_without_refs_still_exports(run_dir, tmp_path):
    rd, cfg = _run(run_dir, tmp_path, refs=False)
    assert ex.export_fish(rd, cfg, Reporter(rd)) == 0
    assert not (rd.export_dir / "fish-dir" / "refs").exists()


def test_export_fails_on_lora_keys(run_dir, tmp_path):
    rd, cfg = _run(run_dir, tmp_path, state={"layers.0.weight": torch.ones(1), "layers.0.lora_A": torch.ones(1)})
    with pytest.raises(ValueError, match="lora"):
        ex.check_export(rd.checkpoints_dir / "final")
    assert ex.export_fish(rd, cfg, Reporter(rd)) == 1
    assert not (rd.export_dir / "fish-dir").exists()


def test_check_export_needs_config_codec_and_weights(run_dir, tmp_path):
    rd, _ = _run(run_dir, tmp_path)
    final = rd.checkpoints_dir / "final"
    ex.check_export(final)
    (final / "codec.pth").unlink()
    with pytest.raises(FileNotFoundError, match="codec.pth"):
        ex.check_export(final)


def test_check_export_needs_weights(run_dir, tmp_path):
    rd, _ = _run(run_dir, tmp_path, state={})
    with pytest.raises(ValueError, match="no weights"):
        ex.check_export(rd.checkpoints_dir / "final")


def test_export_needs_a_complete_final(run_dir, tmp_path):
    rd, cfg = _run(run_dir, tmp_path)
    (rd.checkpoints_dir / "final" / ".complete").unlink()
    assert ex.export_fish(rd, cfg, Reporter(rd)) == 1
    status = json.loads(rd.status_path.read_text(encoding="utf-8"))
    assert "export failed: fish-dir" in status["message"]
