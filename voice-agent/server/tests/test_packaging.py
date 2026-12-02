import tomllib
from pathlib import Path


def test_multipart_is_a_core_dependency():
    # The upload route (UploadFile) is always registered, and FastAPI raises at registration
    # without python-multipart: the bot must start without the optional `rag` extra.
    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert any(d.startswith("python-multipart") for d in project["dependencies"])
    assert not any(d.startswith("python-multipart") for d in project["optional-dependencies"]["rag"])


def test_runtime_pins_av_and_torchaudio_that_work_on_the_vm():
    root = Path(__file__).parents[1]
    runtime = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]["runtime"]
    # PyAV 19 rejects faster-whisper 1.2.1's av.open(..., metadata_errors=...): file-path decodes fail
    assert "av>=11,<19" in runtime
    # torchaudio must match torch (setup_venv.sh installs both 2.7.1 from cu128)
    assert "torch==2.7.1" in runtime and "torchaudio==2.7.1" in runtime
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    versions = {p["name"]: p["version"] for p in lock["package"]}
    assert int(versions["av"].split(".")[0]) < 19
    assert versions["torch"] == versions["torchaudio"] == "2.7.1"
    script = (root.parent / "scripts" / "setup_venv.sh").read_text(encoding="utf-8")
    assert "TORCH=(torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128)" in script
    assert script.count('uv pip install --python .venv "${TORCH[@]}"') == 2
