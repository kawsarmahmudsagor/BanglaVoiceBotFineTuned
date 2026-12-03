import logging

from ytds.__main__ import configure_logging


def test_ytds_info_logs_reach_the_console():
    configure_logging()
    log = logging.getLogger("ytds")
    assert log.isEnabledFor(logging.INFO) and log.handlers
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)  # request lines stay quiet
