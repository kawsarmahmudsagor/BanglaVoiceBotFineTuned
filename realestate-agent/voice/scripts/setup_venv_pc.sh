#!/usr/bin/env bash
# Creates .venv (Python 3.12) for developing and testing revoice on a PC without CUDA: the voicebot server and
# the real-estate backend as editable installs, no torch/GPU runtime.
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

if [ ! -x .venv/bin/python ] && [ ! -x .venv/Scripts/python.exe ]; then
  step "Create Python 3.12 venv"
  uv venv --python 3.12 .venv
fi
step "Install voicebot server, backend and revoice (editable)"
uv pip install --python .venv -e "../../voice-agent/server[dev]" -e "../backend[dev]" -e ".[dev]"
echo "Setup complete."
