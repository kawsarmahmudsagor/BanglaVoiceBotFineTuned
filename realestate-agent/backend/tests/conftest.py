import os

# The tests must never reach a running voice service (it would reload its call slots): nothing listens on this port.
# Set before anything reads the settings.
os.environ["VOICE_INTERNAL_URL"] = "http://127.0.0.1:9"

import pytest
from fastapi.testclient import TestClient

from reapp.api.deps import get_current_admin, get_optional_admin
from reapp.main import app


@pytest.fixture
def api():
    """Client with admin auth overridden."""
    app.dependency_overrides[get_current_admin] = lambda: "pytest"
    app.dependency_overrides[get_optional_admin] = lambda: "pytest"
    yield TestClient(app)
    app.dependency_overrides.pop(get_current_admin, None)
    app.dependency_overrides.pop(get_optional_admin, None)


@pytest.fixture
def anon_api():
    """Client with no session cookie and no auth override, for 401 checks."""
    app.dependency_overrides.pop(get_current_admin, None)
    app.dependency_overrides.pop(get_optional_admin, None)
    return TestClient(app)


@pytest.fixture
def rag_fakes(monkeypatch):
    """Knowledge-base tests without a Chroma server or an API key: an in-memory
    Chroma (chromadb.EphemeralClient, emptied first) and a deterministic local
    bag-of-words embedding, injected through reapp.rag.index's factories."""
    import chromadb

    from reapp.rag import index as rag_index
    from reapp.rag import jobs as rag_jobs
    from reapp.services import agent_config_service
    from fake_embedding import HashEmbedding

    client = chromadb.EphemeralClient()
    for entry in client.list_collections():
        client.delete_collection(entry if isinstance(entry, str) else entry.name)
    rag_index.set_client_factory(lambda: client)
    rag_index.set_embed_model_factory(lambda model, key: HashEmbedding(model_name=model))
    monkeypatch.setattr(agent_config_service, "embedding_api_key", lambda *a, **k: "test-key")
    monkeypatch.setattr(rag_jobs, "embedding_key", lambda config: "test-key")
    yield client
    rag_index.set_client_factory(None)
    rag_index.set_embed_model_factory(None)
