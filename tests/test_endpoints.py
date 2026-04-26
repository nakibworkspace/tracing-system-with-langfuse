"""
Basic tests for the demo endpoints.
Run with: pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient

from src.main import app


@pytest.fixture
def client():
    """Test client with mocked dependencies."""
    # Override Langfuse to disabled for tests
    from src import langfuse_client
    langfuse_client.create_langfuse_context = lambda **kw: langfuse_client.DISABLED
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_embeddings_validation(client):
    """Test that invalid input returns 422."""
    response = client.post(
        "/v2/embeddings",
        json={"input": ""},  # Empty input should fail validation
        headers={"x-user-id": "test_user"},
    )
    assert response.status_code == 422  # Pydantic validation error


def test_chat_validation(client):
    """Test that missing messages returns 422."""
    response = client.post(
        "/v2/chat",
        json={"messages": []},  # Empty messages should fail
        headers={"x-user-id": "test_user"},
    )
    assert response.status_code == 422


@pytest.mark.skip(reason="Requires real API keys")
def test_embeddings_integration(client):
    """Integration test with real API (skip by default)."""
    response = client.post(
        "/v2/embeddings",
        json={"input": "Hello, world!", "model": "mistralai/mistral-embed"},
        headers={"x-user-id": "test_user"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "data" in data
    assert len(data["data"]) == 1