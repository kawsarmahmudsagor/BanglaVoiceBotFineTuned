#!/usr/bin/env bash
# VM dev stack in tmux: Postgres + Chroma (docker), migrations, then backend :8010, scheduler, voice service
# (python -m revoice, :8030) and the frontend (pnpm dev, :3000) in their own tmux windows.
# Usage: scripts/dev.sh [stop]     Attach with: tmux attach -t realestate
set -euo pipefail
cd "$(dirname "$0")/.."
SESSION=realestate

if [ "${1:-}" = "stop" ]; then
  tmux kill-session -t "$SESSION" 2>/dev/null || true
  docker compose stop postgres chroma
  exit 0
fi

[ -f .env ] || { echo "No .env: cp .env.example .env and fill it in first." >&2; exit 1; }
[ -x voice/.venv/bin/python ] || { echo "No voice venv: run voice/scripts/setup_venv.sh first." >&2; exit 1; }
[ -d frontend/node_modules ] || (cd frontend && pnpm install)
tmux has-session -t "$SESSION" 2>/dev/null && { echo "tmux session '$SESSION' already runs (tmux attach -t $SESSION)." >&2; exit 1; }

docker compose up -d --wait postgres chroma
# uv must use backend/.venv, not an activated venv.
(cd backend && env -u VIRTUAL_ENV uv sync --extra dev --quiet && env -u VIRTUAL_ENV uv run alembic upgrade head)

# The voice service reads the voicebot settings (OPENROUTER_API_KEY, LLAMA_CTX, ...) from its environment.
LOAD_ENV='set -a; . ./.env; set +a'
# Each window gets this shell's PATH (uv, pnpm, nvm's node): a tmux server that was already running would give them
# its own, older one, and the voice service starts its F5 workers with uv.
KEEP_PATH="export PATH=$(printf '%q' "$PATH")"
tmux new-session -d -s "$SESSION" -n backend -c "$PWD/backend" \
  "$KEEP_PATH; env -u VIRTUAL_ENV uv run uvicorn reapp.main:app --host 127.0.0.1 --port 8010; read"
tmux new-window -t "$SESSION" -n scheduler -c "$PWD/backend" \
  "$KEEP_PATH; env -u VIRTUAL_ENV uv run python -m reapp.scheduler.worker; read"
tmux new-window -t "$SESSION" -n voice -c "$PWD" \
  "$KEEP_PATH; $LOAD_ENV; voice/.venv/bin/python -m revoice; read"
tmux new-window -t "$SESSION" -n frontend -c "$PWD/frontend" "$KEEP_PATH; pnpm dev; read"

echo "Started. tmux attach -t $SESSION"
echo "From your PC: ssh -L 3000:localhost:3000 <user>@<vm-ip>, then open http://localhost:3000"
