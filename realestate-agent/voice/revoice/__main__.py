"""python -m revoice: the voice service on VOICE_HOST (default 127.0.0.1) : VOICE_PORT (default 8030)."""

import logging

import uvicorn

from revoice.app import create_app, start_service
from revoice.config import VoiceConfig


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = VoiceConfig.load()
    app = create_app(config, startup=lambda: start_service(config))
    uvicorn.run(app, host=config.host, port=config.port)


if __name__ == "__main__":
    main()
