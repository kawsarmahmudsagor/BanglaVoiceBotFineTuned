import pytest


def test_voicebot_and_real_estate_backend_import_side_by_side():
    """voicebot needs the main backend's top-level `app` package; the real-estate backend is `reapp`."""
    import app.core.text as main_text
    import reapp.config as re_config

    assert callable(main_text.bn_normalize)
    assert re_config.get_settings().jwt_secret
    assert "realestate-agent" in re_config.__file__.replace("\\", "/")


def test_tts_worker_resolves_main_backend_text_module():
    # tts_worker needs RealtimeTTS (voicebot[runtime], VM only).
    pytest.importorskip("RealtimeTTS")
    import app.core.text as main_text
    import reapp.config  # noqa: F401
    import voicebot.bn.tts_worker as tts_worker

    assert tts_worker.bn_normalize is main_text.bn_normalize
