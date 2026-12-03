"""`python -m ytds`: serve the API and UI on 127.0.0.1:<YTDS_PORT>."""
from __future__ import annotations

import logging

import uvicorn

from .api import create_app
from .config import load_settings


def configure_logging() -> None:
    """The app's own INFO lines (e.g. "ElevenLabs chunk 3/43 done (key 1 of 3)") go to the console; other
    libraries stay at their defaults, so httpx does not print every request."""
    log = logging.getLogger("ytds")
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
        log.addHandler(handler)


def main() -> None:
    configure_logging()
    settings = load_settings()
    uvicorn.run(create_app(settings), host="127.0.0.1", port=settings.port)


if __name__ == "__main__":
    main()
