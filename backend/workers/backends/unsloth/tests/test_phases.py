"""Phase dispatch sets per-model unsloth env before the family module (and unsloth) is imported."""
import os
import types

from mlops_backend import phases
from mlops_backend.models import MODELS


def _run(monkeypatch, base_model):
    seen = {}

    def fake_import(name, package=None):
        seen["env"] = os.environ.get("UNSLOTH_COMPILE_DISABLE")
        return types.SimpleNamespace(train=lambda rd, cfg, rep: 0)

    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising=False)
    monkeypatch.setattr(phases.importlib, "import_module", fake_import)
    cfg = types.SimpleNamespace(base_model=base_model)
    assert phases.HANDLERS[phases.Phase("train")](None, cfg, None) == 0
    return seen["env"]


def test_gemma4_disables_unsloth_compile(monkeypatch):
    # unsloth's per-block torch.compile of Gemma4TextDecoderLayer breaks gradient-checkpoint recompute.
    assert MODELS["google/gemma-4-E4B-it"].unsloth_compile is False
    assert _run(monkeypatch, "google/gemma-4-E4B-it") == "1"


def test_other_models_keep_unsloth_compile(monkeypatch):
    assert _run(monkeypatch, "Qwen/Qwen3-4B-Instruct-2507") is None
