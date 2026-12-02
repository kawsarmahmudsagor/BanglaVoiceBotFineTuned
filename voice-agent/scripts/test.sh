#!/usr/bin/env bash
# The reference tests import RealtimeTTS, torch and chromadb, so the runtime and rag extras are needed too.
set -euo pipefail
cd "$(dirname "$0")/.."
(cd server && uv run --extra dev --extra runtime --extra rag pytest -q)
npm --prefix web test -- --run
