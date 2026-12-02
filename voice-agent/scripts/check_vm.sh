#!/usr/bin/env bash
# Check the VM prerequisites (v2 spec §2.2: GPU driver and Docker runtime, uv, disk) plus the TTS backend venvs.
# Prints one final OK, or each problem with its fix.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
fail=0

# vmcheck.py prints its own bare "OK" when it finds nothing; drop it so there is one OK at the end.
out="$(python3 "$here/../server/voicebot/vmcheck.py" "$@")" || fail=1
printf '%s\n' "$out" | grep -vx 'OK' || true

for b in f5 chatterbox cosyvoice; do
  if [ ! -d "$repo/backend/workers/backends/$b/.venv" ]; then
    echo "Missing TTS backend venv: backend/workers/backends/$b/.venv (run scripts/setup_venvs.sh at the repo root)."
    fail=1
  fi
done

[ "$fail" -eq 0 ] && echo "OK"
exit "$fail"
