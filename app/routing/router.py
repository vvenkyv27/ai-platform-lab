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

        # Cost is estimated for every surviving candidate (not filtered on
        # yet) so the router can compare cost across them.
        evaluated = [
            CandidateEvaluation(
                model_config=model_config,
                cost_estimate=estimate_request_cost(request, model_config),
            )
            for model_config in candidates
        ]

        return evaluated, rejected_candidates

    def route(self, request: ModelRequest) -> RoutingDecision:
        evaluated, rejected_candidates = self.evaluate_candidates(request)

        if not evaluated:
            raise ValueError(
                "No model in the catalog matches task_type="
                f"{request.task_type!r} and preferred_provider="
                f"{request.preferred_provider!r}"
            )

        # TEMPORARY: no cost-budget or latency filtering yet, so the first
        # remaining candidate (catalog order) is selected.
        selected = evaluated[0]

        return RoutingDecision(
            selected_model=selected.model_config,
            estimated_cost=selected.cost_estimate,
            rejected_candidates=rejected_candidates,
        )
