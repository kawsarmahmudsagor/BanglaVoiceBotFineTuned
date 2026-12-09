import json

from sellerds.pipeline import reprompt
from sellerds.prompt import STYLE_PROMPT, SYSTEM_PROMPT


def test_reprompt_rewrites_system_messages(tmp_path):
    row = {"messages": [{"role": "system", "content": "old"}, {"role": "user", "content": "q"}]}
    for n in ("data.jsonl", "style_only.jsonl"):
        (tmp_path / n).write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert reprompt(tmp_path) == {"data.jsonl": 1, "style_only.jsonl": 1}
    assert json.loads((tmp_path / "data.jsonl").read_text(encoding="utf-8"))["messages"][0]["content"] == SYSTEM_PROMPT
    assert json.loads((tmp_path / "style_only.jsonl").read_text(encoding="utf-8"))["messages"][0]["content"] == STYLE_PROMPT
    assert "Sales Assistant" in SYSTEM_PROMPT and "Sales Assistant" in STYLE_PROMPT
