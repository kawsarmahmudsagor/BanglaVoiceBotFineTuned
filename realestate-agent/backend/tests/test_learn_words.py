import httpx
import pytest

from reapp.api.deps import get_voice_internal
from reapp.main import app
from reapp.services.voice_internal import VoiceInternal


@pytest.fixture
def told():
    calls = []

    class Voice:
        def learn_words(self):
            calls.append(1)

    app.dependency_overrides[get_voice_internal] = Voice
    yield calls
    app.dependency_overrides.pop(get_voice_internal, None)


def test_saving_a_property_tells_the_voice_service(api, told):
    body = {
        "title": "Pytest words",
        "address_line": "Zorvexa Road",
        "city": "Dhaka",
        "property_type": "plot",
        "listing_type": "sale",
        "price": 100,
        "bedrooms": 0,
        "bathrooms": 0,
    }
    created = api.post("/api/properties", json=body)
    assert created.status_code == 201, created.text
    path = f"/api/properties/{created.json()['id']}"
    try:
        assert len(told) == 1
        assert api.patch(path, json={"title": "Pytest words 2"}).status_code == 200
        assert len(told) == 2
        assert api.patch(path, json={"price": "x"}).status_code == 422
        assert len(told) == 2
    finally:
        api.delete(path)


def test_a_missing_voice_service_does_not_break_saving():
    def down(request):
        raise httpx.ConnectError("down")

    VoiceInternal("http://voice.test", "t", transport=httpx.MockTransport(down)).learn_words()
