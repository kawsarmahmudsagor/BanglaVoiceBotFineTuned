import json
from pathlib import Path

import pytest

from voicebot.bn.runs import load_entries, scan_runs
from voicebot.catalog import CatalogError, Entry, _validate, by_slug, load_catalog
from voicebot.config import REPO_ROOT, ConfigError, Settings
from voicebot.llm.select import is_file_model, resolve_llm

CATALOG = REPO_ROOT / "server" / "voicebot" / "catalog.toml"


def llm(slug="qwen3-5-9b", model="unsloth/Qwen3.5-9B-GGUF:Q4_K_M", **kw):
    return Entry(slug=slug, kind="llm", role=None, engine="llamacpp", model=model, device="cuda", family="qwen", **kw)


def test_llm_entry_is_valid():
    _validate(llm())


@pytest.mark.parametrize("bad, msg", [({"role": "final"}, "no role"), ({"engine": "worker"}, "llamacpp")])
def test_llm_entry_rules(bad, msg):
    from dataclasses import replace
    with pytest.raises(CatalogError, match=msg):
        _validate(replace(llm(), **bad))


def test_catalog_has_both_base_llms():
    e = by_slug(load_catalog(CATALOG))
    assert (e["qwen3-5-9b"].kind, e["qwen3-5-9b"].model, e["qwen3-5-9b"].vram_mb) == (
        "llm", "unsloth/Qwen3.5-9B-GGUF:Q4_K_M", 7000)
    assert (e["gemma-4-e4b"].kind, e["gemma-4-e4b"].model, e["gemma-4-e4b"].vram_mb) == (
        "llm", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M", 6500)
    assert e["gemma-4-e4b"].family == "gemma" and e["qwen3-5-9b"].family == "qwen"


def test_catalog_has_bangla_llm_gguf():
    b = by_slug(load_catalog(CATALOG))["bangla-llm-qwen2-5-7b"]
    assert (b.kind, b.engine, b.family, b.vram_mb) == ("llm", "llamacpp", "qwen", 6000)
    assert b.model == "/srv/mlops/models/bangla-llm/Bangla-LLM-Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    assert "FHJibon/Bangla-LLM" in b.label


def make_llm_run(root: Path, rid: str, *, train="seller-ecommerce", base="google/gemma-4-E4B-it", gguf_bytes=2_097_152,
                 write_file=True, name="LLM-SFT · gemma seller"):
    run = root / rid
    (run / "export" / "gguf_gguf").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(
        {"task": "llm-sft", "backend": "unsloth", "base_model": base, "datasets": {"train": {"name": train}}}))
    rel = "gguf_gguf/model.Q4_K_M.gguf"
    (run / "export" / "manifest.json").write_text(json.dumps({"artifacts": [
        {"format": "merged-safetensors", "path": "merged-safetensors"}, {"format": "gguf", "path": rel}]}))
    if write_file:
        with open(run / "export" / rel, "wb") as f:
            f.truncate(gguf_bytes)
    (run / "name.json").write_text(json.dumps({"name": name}))
    return run


def test_scan_lists_llm_gguf_run(tmp_path):
    run = make_llm_run(tmp_path, "r-aaaa0001")
    [e] = scan_runs(tmp_path)
    assert (e.slug, e.kind, e.role, e.engine, e.family) == ("r-aaaa0001", "llm", None, "llamacpp", "gemma")
    assert e.model == str(run / "export" / "gguf_gguf" / "model.Q4_K_M.gguf") and is_file_model(e)
    assert e.vram_mb == 2 + 1200
    assert e.label == "LLM-SFT · gemma seller (r-aaaa0001)"


def test_scan_skips_smoke_and_missing_gguf(tmp_path):
    make_llm_run(tmp_path, "r-aaaa0002", train="smoke-llm-sft-1796798693")
    make_llm_run(tmp_path, "r-aaaa0003", write_file=False)
    make_llm_run(tmp_path, "r-aaaa0004", base="Qwen/Qwen3.5-9B")
    assert [(e.slug, e.family) for e in scan_runs(tmp_path)] == [("r-aaaa0004", "qwen")]


def test_hf_model_is_not_a_file():
    assert not is_file_model(llm())


def env(**kw):
    return Settings.load(env=kw)


def test_resolve_by_llm_model():
    entries = [llm(), llm("gemma-4-e4b", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M")]
    assert resolve_llm(entries, env(LLM_MODEL="gemma-4-e4b")).slug == "gemma-4-e4b"


def test_resolve_by_llama_hf_repo_when_unset():   # Review Focus 1: today's VM .env
    entries = [llm("gemma-4-e4b", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M"), llm()]
    assert resolve_llm(entries, env(LLAMA_HF_REPO="unsloth/Qwen3.5-9B-GGUF:Q4_K_M")).slug == "qwen3-5-9b"


def test_resolve_errors():
    entries = [llm()]
    with pytest.raises(ConfigError, match="LLAMA_HF_REPO matches no llm entry"):
        resolve_llm(entries, env(LLAMA_HF_REPO="other/x:Q4"))
    with pytest.raises(ConfigError, match="LLM_MODEL='nope'"):
        resolve_llm(entries, env(LLM_MODEL="nope"))


def test_real_catalog_resolves_default_settings():
    assert resolve_llm(load_entries(CATALOG, Path("/nonexistent")), env()).slug == "qwen3-5-9b"


def test_startup_llm_without_a_match_runs_without_llm_role():   # final review: other GGUFs kept working before
    from voicebot.llm.select import startup_llm
    assert startup_llm([llm()], env(LLAMA_HF_REPO="unsloth/Qwen3.5-9B-GGUF:Q8_0")) is None
    assert startup_llm([llm()], env()).slug == "qwen3-5-9b"
    with pytest.raises(ConfigError, match="LLM_MODEL='nope'"):
        startup_llm([llm()], env(LLM_MODEL="nope"))
