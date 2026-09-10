import pytest
from pydantic import ValidationError

from app.models.schemas import Message, ModelRequest
from app.routing.catalog import MODEL_CATALOG
from app.routing.router import ModelRouter, RejectedCandidate, RoutingDecision
from app.services.cost import CostEstimate


def test_rejected_candidate_with_estimated_cost():
    candidate = RejectedCandidate(
        model_id="mock-large",
        reason="exceeds max_cost_usd",
        estimated_cost_usd=0.5,
    )
    assert candidate.model_id == "mock-large"
    assert candidate.reason == "exceeds max_cost_usd"
    assert candidate.estimated_cost_usd == 0.5


def test_rejected_candidate_estimated_cost_defaults_to_none():
    candidate = RejectedCandidate(model_id="mock-medium", reason="unsupported task type")
    assert candidate.estimated_cost_usd is None


def test_rejected_candidate_requires_model_id_and_reason():
    with pytest.raises(ValidationError):
        RejectedCandidate(reason="missing model_id")
    with pytest.raises(ValidationError):
        RejectedCandidate(model_id="mock-small")


def test_routing_decision_holds_selected_model_and_estimate():
    cost_estimate = CostEstimate(
        estimated_input_tokens=10,
        max_output_tokens=100,
        estimated_input_cost_usd=0.0001,
        estimated_output_cost_usd=0.0002,
        estimated_total_cost_usd=0.0003,
    )
    decision = RoutingDecision(
        selected_model=MODEL_CATALOG["mock-small"],
        estimated_cost=cost_estimate,
        rejected_candidates=[],
    )
    assert decision.selected_model.model_id == "mock-small"
    assert decision.estimated_cost.estimated_total_cost_usd == 0.0003
    assert decision.rejected_candidates == []


def test_routing_decision_tracks_rejected_candidates():
    cost_estimate = CostEstimate(
        estimated_input_tokens=10,
        max_output_tokens=100,
        estimated_input_cost_usd=0.0001,
        estimated_output_cost_usd=0.0002,
        estimated_total_cost_usd=0.0003,
    )
    rejected = [
        RejectedCandidate(model_id="mock-medium", reason="unsupported task type"),
        RejectedCandidate(
            model_id="mock-large", reason="exceeds max_cost_usd", estimated_cost_usd=1.2
        ),
    ]
    decision = RoutingDecision(
        selected_model=MODEL_CATALOG["mock-small"],
        estimated_cost=cost_estimate,
        rejected_candidates=rejected,
    )
    assert len(decision.rejected_candidates) == 2
    assert decision.rejected_candidates[0].model_id == "mock-medium"
    assert decision.rejected_candidates[1].estimated_cost_usd == 1.2


def test_routing_decision_requires_selected_model_and_estimate():
    with pytest.raises(ValidationError):
        RoutingDecision(rejected_candidates=[])


def test_route_with_no_task_type_rejects_nothing():
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    decision = ModelRouter().route(request)

    assert decision.rejected_candidates == []
    assert decision.selected_model.model_id in MODEL_CATALOG


def test_route_filters_models_missing_task_type():
    request = ModelRequest(
        messages=[Message(role="user", content="hi")], task_type="classification"
    )
    decision = ModelRouter().route(request)

    rejected_ids = {c.model_id for c in decision.rejected_candidates}
    assert rejected_ids == {"mock-large"}
    assert all(c.reason == "unsupported_task_type" for c in decision.rejected_candidates)
    assert decision.selected_model.model_id in {"mock-small", "mock-medium"}
    assert "classification" in decision.selected_model.supported_task_types


def test_route_selects_only_matching_model_for_narrow_task_type():
    request = ModelRequest(
        messages=[Message(role="user", content="hi")], task_type="reasoning-high"
    )
    decision = ModelRouter().route(request)

    rejected_ids = {c.model_id for c in decision.rejected_candidates}
    assert rejected_ids == {"mock-small", "mock-medium"}
    assert decision.selected_model.model_id == "mock-large"


def test_route_raises_when_no_model_supports_task_type():
    request = ModelRequest(
        messages=[Message(role="user", content="hi")], task_type="unknown-task"
    )
    with pytest.raises(ValueError):
        ModelRouter().route(request)


def test_route_returns_cost_estimate_for_selected_model():
    request = ModelRequest(
        messages=[Message(role="user", content="a" * 400)],
        task_type="reasoning-high",
        max_tokens=100,
    )
    decision = ModelRouter().route(request)

    assert decision.estimated_cost.estimated_input_tokens == 100
    assert decision.estimated_cost.max_output_tokens == 100
    assert decision.estimated_cost.estimated_total_cost_usd > 0


def test_route_with_matching_preferred_provider_rejects_nothing():
    request = ModelRequest(
        messages=[Message(role="user", content="hi")], preferred_provider="mock"
    )
    decision = ModelRouter().route(request)

    assert decision.rejected_candidates == []
    assert decision.selected_model.model_id in MODEL_CATALOG


def test_route_rejects_provider_mismatch():
    request = ModelRequest(
        messages=[Message(role="user", content="hi")], preferred_provider="bedrock"
    )
    with pytest.raises(ValueError):
        ModelRouter().route(request)


def test_route_provider_mismatch_reason_recorded(monkeypatch):
    # The real catalog only has "mock" providers, so a mismatch always
    # rejects every candidate. Patch in a synthetic catalog with two
    # providers to verify the reason string on a partial rejection.
    other_provider_model = MODEL_CATALOG["mock-small"].model_copy(
        update={"model_id": "other-provider-model", "provider": "other"}
    )
    test_catalog = {
        "mock-small": MODEL_CATALOG["mock-small"],
        "other-provider-model": other_provider_model,
    }
    monkeypatch.setattr("app.routing.router.MODEL_CATALOG", test_catalog)

    request = ModelRequest(
        messages=[Message(role="user", content="hi")], preferred_provider="other"
    )
    decision = ModelRouter().route(request)

    assert decision.selected_model.model_id == "other-provider-model"
    assert len(decision.rejected_candidates) == 1
    assert decision.rejected_candidates[0].model_id == "mock-small"
    assert decision.rejected_candidates[0].reason == "provider_mismatch"


def test_route_applies_provider_filter_after_task_type_filter():
    request = ModelRequest(
        messages=[Message(role="user", content="hi")],
        task_type="reasoning-high",
        preferred_provider="bedrock",
    )
    with pytest.raises(ValueError):
        ModelRouter().route(request)
