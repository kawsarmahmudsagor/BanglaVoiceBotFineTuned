#!/usr/bin/env bash
# Starts the API in the background and the Vite dev server in the foreground; stops the API on exit.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

[ -x .venv/bin/python ] || { echo "No .venv: run scripts/setup_venv.sh first." >&2; exit 1; }
[ -d web/node_modules ] || { echo "No web/node_modules: run 'npm --prefix web ci' first." >&2; exit 1; }
node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
if [ "$node_major" -lt 20 ]; then
  echo "Node $(node -v 2>/dev/null || echo missing) is too old: the web UI (Vite, Tailwind oxide) needs Node 20 or newer." >&2
  echo "On the VM: 'nvm use 20' (an interactive shell loads it; a plain 'ssh host cmd' gets the system Node 18)." >&2
  exit 1
fi

[ -f .env ] || echo "No .env found: using defaults (cp .env.example .env to change them)." >&2

(cd server && exec "$root/.venv/bin/python" -m voicebot.web) &
API=$!
trap 'kill $API 2>/dev/null || true' EXIT

port="${WEB_PORT:-$(grep -E '^WEB_PORT=' .env 2>/dev/null | tail -1 | cut -d= -f2)}"
port="${port:-8020}"
echo "API starting on port $port (first start loads the models; watch for 'Uvicorn running')."
echo "From your PC: ssh -L $port:localhost:$port -L 5180:localhost:5180 $USER@<vm-ip>"
echo "Then open http://localhost:5180"
npm --prefix web run dev
