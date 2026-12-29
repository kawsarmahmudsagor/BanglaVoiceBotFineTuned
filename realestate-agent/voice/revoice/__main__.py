"""python -m revoice: the voice service on VOICE_HOST (default 127.0.0.1) : VOICE_PORT (default 8030)."""

import logging
import os
import signal

import uvicorn

from reapp.log_files import save_service_log
from revoice.app import create_app, start_service
from revoice.config import VoiceConfig


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # tmux kill-session / respawn-window send SIGHUP, which would end the process without the lifespan shutdown: the
    # slots' TTS servers (fish-speech runs in its own process group) would outlive it and hold their VRAM and port.
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: os.kill(os.getpid(), signal.SIGTERM))
    os.environ.setdefault("F5_COMMA_PIECES", "1")   # read by the F5 workers (tts-playground/worker_f5.py): real comma pauses
    os.environ.setdefault("TTS_SEED", "1")          # voicebot.bn.tts_worker: the seed picked by ear for Sonya
    config = VoiceConfig.load()

    def startup():
        save_service_log("voice", config.logs_dir)   # here, once uvicorn has set up its loggers
        return start_service(config)
    app = create_app(config, startup=startup)
    uvicorn.run(app, host=config.host, port=config.port)


if __name__ == "__main__":
    main()
