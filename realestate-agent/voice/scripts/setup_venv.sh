#!/usr/bin/env bash
# Creates .venv (Python 3.12) with CUDA torch 2.7.1+cu128, the voicebot runtime, the real-estate backend and
# revoice. Linux VM only. Same torch handling as voice-agent/scripts/setup_venv.sh.
set -euo pipefail
cd "$(dirname "$0")/.."

step() { printf '\n==> %s\n' "$1"; }

if [ ! -x .venv/bin/python ]; then
  step "Create Python 3.12 venv"
  uv venv -p 3.12 .venv
fi
TORCH=(torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128)
step "Install CUDA torch + torchaudio"
uv pip install --python .venv "${TORCH[@]}"
step "Install voicebot server[runtime,dev,diarization], backend and revoice (editable)"
uv pip install --python .venv -e "../../voice-agent/server[runtime,dev,diarization]" -e "../backend[dev]" -e ".[dev]"
# A dependency may have pulled in another torch build; put the CUDA one back.
step "Re-assert CUDA torch + torchaudio"
uv pip install --python .venv "${TORCH[@]}"
# RealtimeTTS's sentence splitter (stream2sentence) needs NLTK punkt_tab, installed inside the venv
# (NLTK refuses a group-writable ~/nltk_data).
step "Install NLTK punkt_tab"
mkdir -p .venv/nltk_data && chmod 755 .venv/nltk_data
.venv/bin/python -c "import nltk, sys; sys.exit(0 if nltk.download('punkt_tab', download_dir='.venv/nltk_data', quiet=True) else 1)"
step "Check CUDA"
.venv/bin/python -c "import torch, torchaudio; assert torch.cuda.is_available(), 'CUDA torch not active'; print(torch.__version__, torchaudio.__version__, torch.cuda.get_device_name(0))"
echo "Setup complete."
