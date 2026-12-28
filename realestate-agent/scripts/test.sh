#!/usr/bin/env bash
# Runs the three real-estate suites: backend, voice service, frontend (tests, types, lint, build).
# Needs docker: the backend suite starts its own throwaway Postgres (scripts/test-backend.sh).
# The production build runs everywhere except Windows, where Next's standalone trace step fails
# with a symlink EPERM (Linux/VM builds fine).
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

step "Backend"
scripts/test-backend.sh

step "Voice service"
if [ -x voice/.venv/Scripts/python.exe ]; then VPY=.venv/Scripts/python.exe; else VPY=.venv/bin/python; fi
(cd voice && "$VPY" -m pytest -q)

step "Frontend"
cd frontend
pnpm test
pnpm exec tsc --noEmit
pnpm lint
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*) echo "Skipping pnpm build on Windows (standalone trace symlink EPERM); run it on Linux." ;;
  *) pnpm build ;;
esac

echo
echo "All real-estate suites passed."
