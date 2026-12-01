"""Export phase: layout, manifest, key check (fake loader; no GPU, no kit, no network)."""
import json
import struct

import pytest

from app.core.contract import read_config, write_prepared_refs
from app.core.backend_kit import mark_complete

from mlops_backend import export as ex

MODEL = "BosonLab/chatterbox-bangla"


def _st(path, keys):
    header = {k: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]} for k in keys}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _setup(run_dir, tmp_path, monkeypatch, final_keys=("text_emb.weight", "tfmr.w")):
    rd = run_dir("tts", MODEL, {}, export=["chatterbox-dir"])
    cfg = read_config(rd)
    base = tmp_path / "base"
    base.mkdir()
    _st(base / "t3_cfg.safetensors", ["text_emb.weight", "tfmr.w"])
    monkeypatch.setattr(ex, "base_dir", lambda: base)
    final = rd.checkpoints_dir / "final"
    final.mkdir(parents=True)
    _st(final / "t3_cfg.safetensors", final_keys)
    for n in ("s3gen.safetensors", "ve.safetensors", "tokenizer.json", "conds.pt"):
        (final / n).write_bytes(b"x")
    mark_complete(final)
    prep = tmp_path / "prep"
    (prep / "refs").mkdir(parents=True)
    (prep / "refs" / "a.wav").write_bytes(b"w")
    (prep / "refs" / "a.txt").write_text("t", encoding="utf-8")
    write_prepared_refs(rd, [{"role": "train", "path": str(prep)}])
    return rd, cfg


class Rep:
    def status(self, *a, **k):
        pass


def test_export_layout_and_manifest(run_dir, tmp_path, monkeypatch):
    rd, cfg = _setup(run_dir, tmp_path, monkeypatch)
    loaded = []
    assert ex.export_all(rd, cfg, Rep(), ex.chatterbox_exporters(rd, cfg, loaded.append)) == 0
    out = rd.export_dir / "chatterbox-dir"
    names = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert {"t3_cfg.safetensors", "s3gen.safetensors", "ve.safetensors", "tokenizer.json", "refs/a.wav",
            "refs/a.txt"} <= names
    assert "conds.pt" not in names
    arts = json.loads(rd.export_manifest_path.read_text())["artifacts"]
    assert [(a["format"], a["path"], a["serve_with"]) for a in arts] == [("chatterbox-dir", "chatterbox-dir", "chatterbox")]
    assert loaded == [out]


def test_key_mismatch_fails_export(run_dir, tmp_path, monkeypatch):
    rd, cfg = _setup(run_dir, tmp_path, monkeypatch, final_keys=("t3.text_emb.weight", "tfmr.w"))
    loaded = []
    assert ex.export_all(rd, cfg, Rep(), ex.chatterbox_exporters(rd, cfg, loaded.append)) == 1
    assert not rd.export_manifest_path.exists() and loaded == []
    assert not (rd.export_dir / "chatterbox-dir").exists()


def test_check_keys_names_extra_and_missing(tmp_path):
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    _st(a, ["t3.x", "y"])
    _st(b, ["x", "y"])
    with pytest.raises(ValueError, match=r"extra \['t3.x'\].*missing \['x'\]"):
        ex.check_keys(a, b)
    ex.check_keys(b, b)
