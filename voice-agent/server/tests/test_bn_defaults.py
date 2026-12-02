from voicebot.config import DEFAULT_SYSTEM_PROMPT_BN, Settings
from voicebot.rag.chunker import chunk


def test_defaults_bangla():
    s = Settings.load(env={}, platform="linux")
    assert (s.web_port, s.llama_port, s.stt_final, s.stt_realtime, s.tts_model, s.rag_embedder) == \
           (8020, 8091, "r-5af3e11f", "off", "r-238b721e", "hf:BAAI/bge-m3")
    assert s.system_prompt == DEFAULT_SYSTEM_PROMPT_BN
    assert (s.llm_max_tokens, str(s.voice_runs_root).replace("\\", "/")) == (256, "/srv/mlops/runs")


def test_bangla_prompt_and_rag_template_have_no_latin_letters():
    # The LLM copies the prompt's style; Latin letters in a reply reach the TTS, which cannot say them.
    import re
    from voicebot.config import DEFAULT_RAG_TEMPLATE_BN
    assert not re.search(r"[A-Za-z]", DEFAULT_SYSTEM_PROMPT_BN)
    assert not re.search(r"[A-Za-z]", DEFAULT_RAG_TEMPLATE_BN.replace("{context}", ""))


def test_runs_root_from_setting(tmp_path):
    assert Settings.load(env={"VOICE_RUNS_ROOT": str(tmp_path)}).voice_runs_root == tmp_path


def test_llama_container_name_from_setting():
    from voicebot.llm.llama_server import LlamaServer
    s = Settings.load(env={"LLAMA_RUNTIME": "docker", "LLAMA_CONTAINER": "my-llama"}, platform="linux")
    assert Settings.load(env={}).llama_container == "voice-agent-llama"
    assert LlamaServer(s).command()[4] == "my-llama"


def test_chunker_splits_bangla_danda():
    assert chunk("ক। খ। গ।", 4, 0) == ["ক।", "খ।", "গ।"]
