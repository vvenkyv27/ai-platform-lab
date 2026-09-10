from fastapi.testclient import TestClient

from app.main import app
from app.routing.catalog import MODEL_CATALOG

client = TestClient(app)


def test_chat_returns_model_response_for_valid_request():
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "task_type": "classification",
            "max_tokens": 100,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "mock"
    assert body["model"] in MODEL_CATALOG
    assert "content" in body
    assert body["usage"]["output_tokens"] == 25
    assert body["latency_ms"] >= 0
    assert body["estimated_cost_usd"] >= 0
    assert body["actual_cost_usd"] >= 0


def test_chat_no_eligible_model_returns_422():
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "task_type": "unknown-task",
        },
    )

    assert response.status_code == 422
    assert "unknown-task" in response.json()["detail"]


def test_chat_impossible_budget_returns_422():
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "max_cost_usd": 0.0,
        },
    )

    assert response.status_code == 422


def test_chat_unregistered_provider_returns_500(monkeypatch):
    unregistered_model = MODEL_CATALOG["mock-small"].model_copy(
        update={"model_id": "unregistered-model", "provider": "unregistered"}
    )
    test_catalog = {"unregistered-model": unregistered_model}
    monkeypatch.setattr("app.routing.router.MODEL_CATALOG", test_catalog)

    response = client.post(
        "/v1/chat",
        json={"messages": [{"role": "user", "content": "hello"}]},
    )

    assert response.status_code == 500
    assert "unregistered" in response.json()["detail"]
