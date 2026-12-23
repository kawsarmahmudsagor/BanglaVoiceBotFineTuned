"""The Jev pipeline, off by default: a small decision model starts sure lookups before the main LLM asks for them, and a
lightweight model writes the short line heard meanwhile (session.turn_assist). Off, a reply is the main LLM alone."""
