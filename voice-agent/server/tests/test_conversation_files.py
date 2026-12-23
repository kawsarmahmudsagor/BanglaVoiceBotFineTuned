from voicebot.conversation_files import ConversationLog


def turn(text, reply, **extra):
    return {"turn_id": 1, "ts": "2026-12-23T10:00:05+00:00", "origin_ts": "2026-12-23T10:00:00+00:00",
            "transcript": text, "reply": reply, **extra}


def files(tmp_path):
    return sorted((tmp_path / "conversations").glob("*.txt"))


def test_one_readable_file_per_conversation(tmp_path):
    sink = ConversationLog(tmp_path)
    sink({"event": "greeting", "text": "আসসালামু আলাইকুম", "ts": "2026-12-23T09:59:58+00:00"})
    assert files(tmp_path) == []                     # nothing said yet
    sink(turn("দাম কত?", "দাম ৫০০ টাকা।", tool_calls=[{"name": "get_price", "arguments": {"id": 7}}]))
    sink({"event": "diar_ignored", "text": "someone else"})
    sink(turn("আচ্ছা", "ধন্যবাদ, আবার আসবেন।", heard="ধন্যবাদ,", interrupted=True))
    (path,) = files(tmp_path)
    said = [x.split("] ", 1)[1] for x in path.read_text(encoding="utf-8").splitlines() if x.startswith("[")]
    assert said == ["Bot: আসসালামু আলাইকুম", "You: দাম কত?", '  (tool) get_price {"id": 7}', "Bot: দাম ৫০০ টাকা।",
                    "You: আচ্ছা", "Bot: ধন্যবাদ,  (interrupted)"]
    sink({"event": "conversation_cleared"})
    sink(turn("হ্যালো", "জি বলুন"))
    assert len(files(tmp_path)) == 2


def test_never_raises(tmp_path):
    (tmp_path / "conversations").write_text("a file where the folder should be")
    ConversationLog(tmp_path)(turn("হ্যালো", "জি"))
