# chatterbox (worker venv only)

The Python environment the TTS playground runs its Chatterbox worker in (`tts-playground/worker_chatterbox.py`,
started as `uv run --frozen --project backend/workers/backends/chatterbox python tts-playground/worker.py chatterbox`).

It has no `capabilities.json`, so the training platform does not list it as a backend: Chatterbox can be listened to
in the playground, not fine-tuned here yet.

Model code: BosonLab's copy of [gokhaneraslan/chatterbox-finetuning](https://github.com/gokhaneraslan/chatterbox-finetuning)
(Apache-2.0), downloaded at run time from the [BosonLab/chatterbox-bangla Space](https://huggingface.co/spaces/BosonLab/chatterbox-bangla)
at a pinned revision. That copy already builds T3 with the 2,530-token Bangla vocabulary, so the model card's
one-line patch is not needed.

    cd backend/workers/backends/chatterbox && uv sync
