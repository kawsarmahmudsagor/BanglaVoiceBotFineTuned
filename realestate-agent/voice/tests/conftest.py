"""Shared fixtures."""

import pytest


@pytest.fixture
def secret() -> str:
    return "test-secret"
