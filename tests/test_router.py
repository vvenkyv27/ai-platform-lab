import pytest
from pydantic import ValidationError

from app.routing.catalog import MODEL_CATALOG
from app.routing.router import RejectedCandidate, RoutingDecision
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
