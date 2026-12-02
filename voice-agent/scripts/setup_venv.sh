#!/usr/bin/env bash
# Creates .venv (Python 3.12) with CUDA torch 2.7.1+cu128, the RealtimeSTT/RealtimeTTS git deps and the server,
# and installs the web UI dependencies. Linux VM only (llamacpp backend).
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

if [ ! -x .venv/bin/python ]; then
  step "Create Python 3.12 venv"
  uv venv -p 3.12 .venv
fi
# torch and torchaudio always together from the cu128 index: RealtimeSTT pulls torchaudio, and a torchaudio built
# for another torch/CUDA (2.11 is CUDA 13) fails to import (libcudart.so.13), which breaks transformers (CT2
# conversion, diarizer). Nothing pulls torchvision.
TORCH=(torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128)
step "Install CUDA torch + torchaudio"
uv pip install --python .venv "${TORCH[@]}"
step "Install the runtime (RealtimeSTT/RealtimeTTS git deps), server[runtime,dev,rag,diarization]"
uv pip install --python .venv -e "server[runtime,dev,rag,diarization]"
# A dependency may have pulled in another torch build; put the CUDA one back.
step "Re-assert CUDA torch + torchaudio"
uv pip install --python .venv "${TORCH[@]}"
# RealtimeTTS's sentence splitter (stream2sentence) needs NLTK punkt_tab. Install it inside the venv:
# NLTK refuses a group-writable ~/nltk_data, and a failed download leaves every turn silent.
step "Install NLTK punkt_tab"
mkdir -p .venv/nltk_data && chmod 755 .venv/nltk_data
.venv/bin/python -c "import nltk, sys; sys.exit(0 if nltk.download('punkt_tab', download_dir='.venv/nltk_data', quiet=True) else 1)"
step "Check CUDA"
.venv/bin/python -c "import torch, torchaudio; assert torch.cuda.is_available(), 'CUDA torch not active'; print(torch.__version__, torchaudio.__version__, torch.cuda.get_device_name(0))"
if [ -f web/package.json ]; then
  step "Install web dependencies (npm ci: installs from package-lock.json without rewriting it)"
  node_major="$(node -p 'process.versions.node.split(".")[0]' 2>/dev/null || echo 0)"
  if [ "$node_major" -lt 20 ]; then
    echo "Node $(node -v 2>/dev/null || echo missing) is too old: the web UI (Vite, Tailwind oxide) needs Node 20 or newer." >&2
    echo "On the VM: 'nvm use 20' (an interactive shell loads it; a plain 'ssh host cmd' gets the system Node 18)." >&2
    exit 1
  fi
  npm --prefix web ci
fi
echo "Setup complete."
