from reapp.scripts.prompts_doc import DOC, render


def test_the_prompts_document_matches_the_code():
    assert DOC.read_text(encoding="utf-8") == render(), (
        "PROMPTS_AND_GUARDRAILS.md is out of date: run python -m reapp.scripts.prompts_doc"
    )
