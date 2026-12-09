import threading
from pathlib import Path

import pytest

from voicebot.catalog import Entry
from voicebot.config import Settings
from voicebot.llm.base import GenerationParams, LLMError
from voicebot.llm.factory import make_backend
from voicebot.llm.llama_server import LlamaServer, LlamaServerError
from voicebot.llm.llamacpp_backend import LlamaCppBackend


def entry(slug, model, label=None):
    return Entry(slug=slug, kind="llm", role=None, engine="llamacpp", model=model, device="cuda", family="gemma",
                 label=label)


GEMMA = entry("gemma-4-e4b", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M", "Base · Gemma")
RUN = entry("r-9ee46006", "/srv/mlops/runs/r-9ee46006/export/gguf_gguf/gemma-4-E4B-it.Q4_K_M.gguf", "Toolfmt (r-9ee46006)")
TAIL = ["--jinja", "-ngl", "99", "-np", "1", "-c", "8192"]


def test_command_hf_entry_binary(tmp_path):
    s = Settings.load(env={"LLAMA_SERVER_PATH": str(tmp_path / "ls.exe")}, platform="win32")
    cmd = LlamaServer(s, model=GEMMA).command()
    assert cmd[1:4] == ["-hf", "unsloth/gemma-4-E4B-it-GGUF:Q4_K_M", "--no-mmproj"]


def test_command_file_binary(tmp_path):
    s = Settings.load(env={"LLAMA_SERVER_PATH": str(tmp_path / "ls.exe")}, platform="win32")
    cmd = LlamaServer(s, model=RUN).command()
    assert cmd[1:3] == ["-m", RUN.model] and "-hf" not in cmd and cmd[3:10] == TAIL


def test_command_file_docker_mounts_folder_read_only(tmp_path):   # Review Focus 4
    s = Settings.load(env={"LLAMA_RUNTIME": "docker"}, platform="linux")
    cmd = LlamaServer(s, model=RUN, home=tmp_path).command()
    assert "-hf" not in cmd
    i = cmd.index("-m")
    assert cmd[i + 1] == "/models/gemma-4-E4B-it.Q4_K_M.gguf"
    assert "/srv/mlops/runs/r-9ee46006/export/gguf_gguf:/models:ro" in cmd
    assert cmd.index("/srv/mlops/runs/r-9ee46006/export/gguf_gguf:/models:ro") < cmd.index(s.llama_image) < i


def test_command_without_model_uses_llama_hf_repo(tmp_path):
    s = Settings.load(env={"LLAMA_SERVER_PATH": str(tmp_path / "ls.exe")}, platform="win32")
    assert LlamaServer(s).command()[1:3] == ["-hf", "unsloth/Qwen3.5-9B-GGUF:Q4_K_M"]


class Servers:
    """server_factory stand-in: records (event, slug); fail = slugs whose start raises."""
    def __init__(self, fail=()):
        self.calls, self.fail = [], set(fail)

    def __call__(self, settings, model=None):
        rec, fail = self.calls, self.fail
        slug = model.slug if model is not None else None

        class S:
            def start(self):
                rec.append(("start", slug))
                if slug in fail:
                    raise LlamaServerError(f"{slug} would not start")

            def close(self):
                rec.append(("close", slug))
        return S()


class Client:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                raise AssertionError("not called")


def backend(servers, e=GEMMA, **env):
    return LlamaCppBackend(Settings.load(env=env), entry=e, client=Client(), server_factory=servers)


def test_start_passes_entry_and_label():
    sv = Servers(); b = backend(sv); b.start()
    assert sv.calls == [("start", "gemma-4-e4b")] and b.model_label == "Base · Gemma" and b.switchable


def test_switch_restarts_with_new_model():
    sv = Servers(); b = backend(sv); b.start()
    b.switch(RUN)
    assert sv.calls[1:] == [("close", "gemma-4-e4b"), ("start", "r-9ee46006")]
    assert b.entry is RUN and b.model_label == "Toolfmt (r-9ee46006)"


def test_failed_switch_restarts_previous():   # Review Focus 2
    sv = Servers(fail={"r-9ee46006"}); b = backend(sv); b.start()
    with pytest.raises(LLMError, match="r-9ee46006 would not start"):
        b.switch(RUN)
    assert sv.calls[-1] == ("start", "gemma-4-e4b") and b.entry is GEMMA and b.model_label == "Base · Gemma"


def test_double_failure_leaves_no_server():
    sv = Servers(fail={"r-9ee46006"}); b = backend(sv); b.start()
    sv.fail.add("gemma-4-e4b")
    with pytest.raises(LLMError, match="restarting gemma-4-e4b also failed"):
        b.switch(RUN)
    with pytest.raises(LLMError, match="no LLM is loaded"):
        list(b.stream([{"role": "user", "content": "x"}], GenerationParams(0.7, 0.8, 8), threading.Event()))
    sv.fail.clear(); b.switch(GEMMA)   # a later switch recovers
    assert b.entry is GEMMA and sv.calls[-1] == ("start", "gemma-4-e4b")


def test_not_switchable_without_autostart_or_entry():
    assert not backend(Servers(), LLAMA_AUTOSTART="false").switchable
    assert not backend(Servers(), e=None).switchable
    with pytest.raises(LLMError, match="LLAMA_AUTOSTART"):
        backend(Servers(), LLAMA_AUTOSTART="false").switch(RUN)


def test_factory_passes_entry():
    b = make_backend(Settings.load(env={"LLM_BACKEND": "llamacpp"}), GEMMA)
    assert b.entry is GEMMA and b.model_label == "Base · Gemma"


def test_close_during_switch_stops_the_new_server():   # final review: no llama-server outlives the session
    sv = Servers(); b = backend(sv); b.start()
    orig = sv.__call__

    class Closing(Servers):
        def __call__(self, settings, model=None):
            srv = Servers.__call__(self, settings, model)
            start = srv.start
            def start_then_session_closes():
                start(); b.close()
            srv.start = start_then_session_closes
            return srv
    b._server_factory = Closing()
    b._server_factory.calls = sv.calls
    with pytest.raises(LLMError, match="closed"):
        b.switch(RUN)
    assert sv.calls[-2:] == [("start", "r-9ee46006"), ("close", "r-9ee46006")]
