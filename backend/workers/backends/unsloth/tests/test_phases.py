"""Phase dispatch sets per-model unsloth env before the family module (and unsloth) is imported."""
import os
import types

from mlops_backend import phases
from mlops_backend.models import MODELS

KEYS = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_DECODE_CUDA_GRAPHS")


def _run(monkeypatch, base_model):
    seen = {}

    def fake_import(name, package=None):
        seen.update({k: os.environ.get(k) for k in KEYS})
        return types.SimpleNamespace(train=lambda rd, cfg, rep: 0)

    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(phases.importlib, "import_module", fake_import)
    cfg = types.SimpleNamespace(base_model=base_model)
    assert phases.HANDLERS[phases.Phase("train")](None, cfg, None) == 0
    return seen


def test_gemma4_sets_unsloth_env(monkeypatch):
    # unsloth 2026.11.9 + Gemma 4: per-block compile breaks gradient-checkpoint recompute, and decode CUDA graphs
    # leave a capture open so torch.cuda.empty_cache() asserts after generate().
    assert _run(monkeypatch, "google/gemma-4-E4B-it") == {
        "UNSLOTH_COMPILE_DISABLE": "1", "UNSLOTH_DECODE_CUDA_GRAPHS": "0"}


def test_other_models_leave_unsloth_env_alone(monkeypatch):
    assert MODELS["Qwen/Qwen3-4B-Instruct-2507"].unsloth_env == ()
    assert _run(monkeypatch, "Qwen/Qwen3-4B-Instruct-2507") == {k: None for k in KEYS}
