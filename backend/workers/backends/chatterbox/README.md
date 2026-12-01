# chatterbox (training backend and playground worker venv)

Training backend for [BosonLab/chatterbox-bangla](https://huggingface.co/BosonLab/chatterbox-bangla): fine-tunes the
T3 module only (methods `full` and `lora`; S3Gen and the voice encoder stay frozen). It is also the Python
environment the TTS playground runs its Chatterbox worker in (`tts-playground/worker_chatterbox.py`, started as
`uv run --frozen --project backend/workers/backends/chatterbox python tts-playground/worker.py chatterbox`).

Model code: BosonLab's copy of [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning)
(Apache-2.0), downloaded at run time from the [BosonLab/chatterbox-bangla Space](https://huggingface.co/spaces/BosonLab/chatterbox-bangla)
at a pinned revision (`mlops_backend/code.py`). That copy already builds T3 with the 2,530-token Bangla vocabulary.

Install on the VM (the playground uses the same venv):

    cd backend/workers/backends/chatterbox && uv sync

Tests (CPU): `PYTHONPATH=backend/workers/backends uv run --project backend/workers/backends/chatterbox pytest backend/workers/backends/chatterbox/tests -m "not heavy" --confcutdir backend/workers/backends/chatterbox -q`
