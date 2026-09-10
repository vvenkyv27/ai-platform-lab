from fastapi.testclient import TestClient

from app.main import app
from app.routing.catalog import MODEL_CATALOG

client = TestClient(app)


def test_chat_returns_response_and_routing_for_valid_request():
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

    model_response = body["response"]
    assert model_response["provider"] == "mock"
    assert model_response["model"] in MODEL_CATALOG
    assert "content" in model_response
    assert model_response["usage"]["output_tokens"] == 25
    assert model_response["latency_ms"] >= 0
    assert model_response["estimated_cost_usd"] >= 0
    assert model_response["actual_cost_usd"] >= 0

    routing = body["routing"]
    assert routing["selected_model"]["model_id"] == model_response["model"]
    assert routing["estimated_cost_usd"] >= 0
    assert isinstance(routing["rejected_candidates"], list)


def test_chat_routing_lists_rejected_candidates_with_reasons():
    # task_type="classification" is unsupported by mock-large, so it must
    # appear in rejected_candidates with reason "unsupported_task_type".
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "hello"}],
            "task_type": "classification",
        },
    )

    assert response.status_code == 200
    rejected = response.json()["routing"]["rejected_candidates"]
    rejected_by_id = {c["model_id"]: c for c in rejected}

    assert "mock-large" in rejected_by_id
    assert rejected_by_id["mock-large"]["reason"] == "unsupported_task_type"
    assert rejected_by_id["mock-large"]["estimated_cost_usd"] is None


def test_chat_routing_records_estimated_cost_for_budget_rejections():
    # mock-large costs far more than $0.001, so it should be rejected for
    # budget with its estimated_cost_usd populated (not None).
    response = client.post(
        "/v1/chat",
        json={
            "messages": [{"role": "user", "content": "a" * 400}],
            "max_tokens": 1000,
            "max_cost_usd": 0.001,
        },
    )

    assert response.status_code == 200
    rejected = response.json()["routing"]["rejected_candidates"]
    rejected_by_id = {c["model_id"]: c for c in rejected}

    assert rejected_by_id["mock-large"]["reason"] == "exceeds_cost_budget"
    assert rejected_by_id["mock-large"]["estimated_cost_usd"] is not None
    assert rejected_by_id["mock-large"]["estimated_cost_usd"] > 0.001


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
