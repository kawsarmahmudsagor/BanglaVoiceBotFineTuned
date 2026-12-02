import json

from voicebot.bn.llm_check import PROMPTS, check_reply, load_vocab, main, summarize
from voicebot.bn.runs import load_entries
from voicebot.bench import run_stt, run_tts
from voicebot.catalog import by_slug
from voicebot.config import REPO_ROOT

VOCAB = set(" ।,আমিবযহরকঅচছ০১২৩৪৫৬৭৮৯")
BENCH = REPO_ROOT / "bench"


def bangla(s: str) -> bool:
    return any(0x980 <= ord(c) <= 0x9FF for c in s)


def test_check_reply_flags_latin_and_cap():
    r = check_reply("আমি AI ব্যবহার করি", tokens=256, max_tokens=256, vocab=VOCAB)
    assert r["hit_max_tokens"] and r["latin_chars"] == ["A", "I"] and r["tokens"] == 256


def test_check_reply_missing_vocab_after_normalize():
    # normalize turns the taka sign and digits into words, so neither is reported; the dash becomes a comma
    r = check_reply("আমি ৳৫০০ — খরচ করি", tokens=10, max_tokens=256, vocab=VOCAB)
    assert not r["hit_max_tokens"] and "৳" not in r["missing_vocab"] and "৫" not in r["missing_vocab"]
    assert "—" not in r["missing_vocab"] and r["missing_vocab"]  # words outside the toy vocab remain


def test_check_reply_clean():
    assert check_reply("আমি", tokens=1, max_tokens=8, vocab=VOCAB) == {
        "tokens": 1, "hit_max_tokens": False, "latin_chars": [], "missing_vocab": []}


def test_load_vocab_keeps_the_space_line(tmp_path):
    p = tmp_path / "vocab.txt"
    p.write_text(" \nআ\nি\n", encoding="utf-8")
    assert load_vocab(p) == {" ", "আ", "ি"}


def test_prompts_file_has_20_bangla_prompts():
    lines = [l for l in PROMPTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 20 and all(bangla(l) for l in lines)
    assert any(" >> " in l for l in lines)  # follow-ups that need history
    assert any("৳" in l for l in lines)


def test_bench_data_files_are_bangla():
    for name in ("sentences.txt", "prompts.txt"):
        lines = [l for l in (BENCH / name).read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 20 and all(bangla(l) for l in lines), name


def test_check_reply_truncated_signal_wins_over_count():
    assert check_reply("আমি", tokens=10, max_tokens=256, vocab=VOCAB, truncated=True)["hit_max_tokens"]
    assert not check_reply("আমি", tokens=256, max_tokens=256, vocab=VOCAB, truncated=False)["hit_max_tokens"]


class FakeBackend:
    name, model_label = "fake", "fake-model"
    last_finish_reason = last_usage = None

    def __init__(self, replies):
        self.replies, self.calls, self.closed = replies, [], False

    def start(self): pass

    def close(self): self.closed = True

    def stream(self, messages, params, stop_event):
        self.calls.append((list(messages), params))
        yield from self.replies[len(self.calls) - 1]


def test_main_writes_jsonl_and_summary(tmp_path, capsys, monkeypatch):
    prompts = tmp_path / "p.txt"
    prompts.write_text("প্রথম\nএকটি >> আরেকটি\n", encoding="utf-8")
    vocab = tmp_path / "v.txt"
    vocab.write_text("\n".join(" আমিউত্তরদ"), encoding="utf-8")
    backend = FakeBackend([["আমি ", "AI"], ["উত্তর", " দিই"], ["আমি"]])
    monkeypatch.setattr("voicebot.bn.llm_check.LOGS", tmp_path / "logs")
    rc = main(["--max-tokens", "2", "--vocab", str(vocab), "--prompts", str(prompts)], backend_factory=lambda s: backend)
    assert rc == 0 and backend.closed
    rows = [json.loads(l) for l in (tmp_path / "logs" / "llm_check.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 and rows[0]["latin_chars"] == ["A", "I"] and rows[0]["hit_max_tokens"]
    assert backend.calls[0][1].max_tokens == 2
    follow = backend.calls[2][0]  # second turn of the follow-up carries the history
    assert [m["role"] for m in follow] == ["system", "user", "assistant", "user"] and follow[2]["content"] == "উত্তর দিই"
    out = capsys.readouterr().out
    assert "hit max tokens: 1/2" in out and "Latin letters: 1/2" in out
    assert summarize(rows)["replies_with_latin"] == 1


def test_main_uses_finish_reason_and_usage_when_reported(tmp_path, monkeypatch):
    prompts = tmp_path / "p.txt"
    prompts.write_text("প্রথম\n", encoding="utf-8")

    class Usage(FakeBackend):
        def stream(self, messages, params, stop_event):
            yield "আমি"  # one visible chunk although 64 tokens were generated (empty chunks were dropped)
            self.last_finish_reason, self.last_usage = "length", 64

    monkeypatch.setattr("voicebot.bn.llm_check.LOGS", tmp_path / "logs")
    main(["--max-tokens", "64", "--vocab", str(tmp_path / "none"), "--prompts", str(prompts)],
         backend_factory=lambda s: Usage([]))
    row = json.loads((tmp_path / "logs" / "llm_check.jsonl").read_text(encoding="utf-8"))
    assert (row["tokens"], row["hit_max_tokens"], row["tokens_source"]) == (64, True, "usage")


def test_main_marks_chunk_fallback(tmp_path, monkeypatch, capsys):
    prompts = tmp_path / "p.txt"
    prompts.write_text("প্রথম\n", encoding="utf-8")
    monkeypatch.setattr("voicebot.bn.llm_check.LOGS", tmp_path / "logs")
    main(["--vocab", str(tmp_path / "none"), "--prompts", str(prompts)],
         backend_factory=lambda s: FakeBackend([["আমি", " ভালো"]]))
    row = json.loads((tmp_path / "logs" / "llm_check.jsonl").read_text(encoding="utf-8"))
    assert (row["tokens"], row["tokens_source"]) == (2, "chunks") and "chunk counts" in capsys.readouterr().out


def test_bench_runners_accept_worker_entries(tmp_path):
    entries = by_slug(load_entries(REPO_ROOT / "server" / "voicebot" / "catalog.toml", tmp_path))
    assert run_tts.DEFAULT_CATALOG.name == "catalog.toml" and entries["indicf5"].engine == "worker"
    assert run_tts.is_worker(entries["indicf5"]) and not run_tts.is_worker(entries["whisper-turbo-bn"])
    cmd = run_stt.server_command(entries["whisper-turbo-bn"], 8766, None, "py")
    assert cmd[cmd.index("--language") + 1] == "bn" and cmd[cmd.index("--model") + 1].endswith("turbo-bn")


def test_main_appends_each_row_as_it_completes(tmp_path, monkeypatch):
    prompts = tmp_path / "p.txt"
    prompts.write_text("প্রথম\nদ্বিতীয়\n", encoding="utf-8")
    log = tmp_path / "logs" / "llm_check.jsonl"
    log.parent.mkdir(); log.write_text('{"old": "run"}\n', encoding="utf-8")
    monkeypatch.setattr("voicebot.bn.llm_check.LOGS", tmp_path / "logs")
    seen = []

    class Crashing(FakeBackend):
        def stream(self, messages, params, stop_event):
            seen.append(log.read_text(encoding="utf-8"))   # what is on disk before each reply
            if len(seen) == 2:
                raise RuntimeError("llama-server died")
            yield "আমি"

    try:
        main(["--vocab", str(tmp_path / "none"), "--prompts", str(prompts)], backend_factory=lambda s: Crashing([]))
    except RuntimeError:
        pass
    assert seen[0] == ""                       # the previous run's rows are gone
    rows = [json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
    assert [r["prompt"] for r in rows] == ["প্রথম"]   # the first reply survived the crash


def test_max_tokens_zero_is_refused_not_replaced(tmp_path, monkeypatch, capsys):
    import pytest
    monkeypatch.setattr("voicebot.bn.llm_check.LOGS", tmp_path / "logs")
    with pytest.raises(SystemExit) as e:
        main(["--max-tokens", "0", "--prompts", str(PROMPTS)], backend_factory=lambda s: FakeBackend([]))
    assert e.value.code == 2 and "--max-tokens must be at least 1" in capsys.readouterr().err
