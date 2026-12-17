# fish (training backend)

LoRA fine-tuning of [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro) (Fish Audio S2 Pro, 4.4B dual-AR)
on a Bangla TTS dataset, with upstream [fish-speech](https://github.com/fishaudio/fish-speech) at the commit on line 1
of `UPSTREAM_COMMIT` (branch `s2-sft`; main has no training code). Method `lora` only; export `fish-dir`.

License: Fish Audio Research License, **non-commercial**. Runs are benchmark-only.

Install on the VM (clones fish-speech into `.upstream/` and writes a .pth for it):

    bash scripts/setup_venvs.sh

Tests (CPU, workspace venv; torch tests skip): `bash scripts/test_backend.sh fish`

Tests (VM, backend venv): `PYTHONPATH=backend/workers/backends uv run --project backend/workers/backends/fish pytest backend/workers/backends/fish/tests -m "not heavy" --confcutdir backend/workers/backends/fish -q`
