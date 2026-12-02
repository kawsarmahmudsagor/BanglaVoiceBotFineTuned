#!/usr/bin/env bash
# Check the VM prerequisites (v2 spec §2.2) plus the TTS backend venvs. Prints OK, or each problem with its fix.
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
fail=0

python3 "$here/../server/voicebot/vmcheck.py" "$@" || fail=1

for b in f5 chatterbox cosyvoice; do
  if [ ! -d "$repo/backend/workers/backends/$b/.venv" ]; then
    echo "Missing TTS backend venv: backend/workers/backends/$b/.venv (run scripts/setup_venvs.sh at the repo root)." >&2
    fail=1
  fi
done
nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi failed: check the NVIDIA driver." >&2; fail=1; }

[ "$fail" -eq 0 ] && echo "OK (backend venvs and nvidia-smi)"
exit "$fail"
