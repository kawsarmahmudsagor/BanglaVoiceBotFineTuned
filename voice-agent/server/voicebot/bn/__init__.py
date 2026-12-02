"""Bangla adaptations of the voice agent.

UNSUPPORTED: reference features that do not work for Bangla, with the reason the UI shows (GET /api/config
"unsupported"; the session refuses the matching settings)."""

UNSUPPORTED = {
    "word_align": "word alignment does not support Bangla script",
    "barge_in_words": "words barge-in needs realtime STT, which is off for Bangla",
}
