from typing import NamedTuple, Optional

from pydantic import BaseModel

from app.models.schemas import ModelRequest
from app.routing.catalog import MODEL_CATALOG, ModelConfig
from app.services.cost import CostEstimate, estimate_request_cost


class RejectedCandidate(BaseModel):
    model_id: str
    reason: str
    estimated_cost_usd: Optional[float] = None


class RoutingDecision(BaseModel):
    selected_model: ModelConfig
    estimated_cost: CostEstimate
    rejected_candidates: list[RejectedCandidate]


class CandidateEvaluation(NamedTuple):
    model_config: ModelConfig
    cost_estimate: CostEstimate


class NoEligibleModelError(Exception):
    """Raised when no model in the catalog satisfies the requested constraints."""


class ModelRouter:
    def evaluate_candidates(
        self, request: ModelRequest
    ) -> tuple[list[CandidateEvaluation], list[RejectedCandidate]]:
        rejected_candidates: list[RejectedCandidate] = []
        candidates: list[ModelConfig] = []

        for model_config in MODEL_CATALOG.values():
            if (
                request.task_type is not None
                and request.task_type not in model_config.supported_task_types
            ):
                rejected_candidates.append(
                    RejectedCandidate(
                        model_id=model_config.model_id,
                        reason="unsupported_task_type",
                    )
                )
                continue

            if (
                request.preferred_provider is not None
                and model_config.provider != request.preferred_provider
            ):
                rejected_candidates.append(
                    RejectedCandidate(
                        model_id=model_config.model_id,
                        reason="provider_mismatch",
                    )
                )
                continue

            candidates.append(model_config)

        evaluated: list[CandidateEvaluation] = []
        for model_config in candidates:
            cost_estimate = estimate_request_cost(request, model_config)

            if (
                request.max_cost_usd is not None
                and cost_estimate.estimated_total_cost_usd > request.max_cost_usd
            ):
                rejected_candidates.append(
                    RejectedCandidate(
                        model_id=model_config.model_id,
                        reason="exceeds_cost_budget",
                        estimated_cost_usd=cost_estimate.estimated_total_cost_usd,
                    )
                )
                continue

            evaluated.append(
                CandidateEvaluation(model_config=model_config, cost_estimate=cost_estimate)
            )

        return evaluated, rejected_candidates

    def route(self, request: ModelRequest) -> RoutingDecision:
        evaluated, rejected_candidates = self.evaluate_candidates(request)

        if not evaluated:
            raise NoEligibleModelError(
                "No model satisfies the requested constraints: "
                f"task_type={request.task_type!r}, "
                f"preferred_provider={request.preferred_provider!r}, "
                f"max_cost_usd={request.max_cost_usd!r}"
            )

        # Among surviving candidates, prefer the highest quality_score.
        # No latency filtering/tie-breaking yet.
        selected = max(evaluated, key=lambda item: item.model_config.quality_score)

        return RoutingDecision(
            selected_model=selected.model_config,
            estimated_cost=selected.cost_estimate,
            rejected_candidates=rejected_candidates,
        )
