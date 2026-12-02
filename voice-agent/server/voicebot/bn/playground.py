"""The tts-playground modules (worker client, RealtimeTTS engine, sentence splitter, reference registry), reused
in place, not copied: <repo>/tts-playground goes on sys.path once and its modules are re-exported here, so a fix
there (model-specification/TTS/) reaches the voice agent too. Importing this module imports RealtimeTTS."""
from __future__ import annotations

import sys

from voicebot.config import REPO_ROOT

REPO = REPO_ROOT.parent  # the repo root: backend venvs live in REPO/backend/workers/backends/<family>
PLAYGROUND = REPO / "tts-playground"

# Appended, not inserted first: nothing else on the path provides client, engine, registry or textsplit (checked
# against the server venv), so the playground's modules still resolve and never shadow an installed package.
if str(PLAYGROUND) not in sys.path:
    sys.path.append(str(PLAYGROUND))

import registry  # noqa: E402
import textsplit  # noqa: E402
from client import WorkerClient, WorkerError, worker_command  # noqa: E402
from engine import SentenceTiming, WorkerEngine  # noqa: E402
from registry import Ref, RefUnavailable, doc_refs, fetch_ref, ref_wav, refs_for  # noqa: E402

__all__ = ["PLAYGROUND", "REPO", "Ref", "RefUnavailable", "SentenceTiming", "WorkerClient", "WorkerEngine",
           "WorkerError", "doc_refs", "fetch_ref", "ref_wav", "refs_for", "registry", "textsplit", "worker_command"]
