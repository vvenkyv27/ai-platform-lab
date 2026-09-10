from typing import Optional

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


class ModelRouter:
    def route(self, request: ModelRequest) -> RoutingDecision:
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

        if not candidates:
            raise ValueError(
                "No model in the catalog matches task_type="
                f"{request.task_type!r} and preferred_provider="
                f"{request.preferred_provider!r}"
            )

        # TEMPORARY: no cost-budget or latency filtering yet, so the first
        # remaining candidate (catalog order) is selected.
        selected_model = candidates[0]
        estimated_cost = estimate_request_cost(request, selected_model)

        return RoutingDecision(
            selected_model=selected_model,
            estimated_cost=estimated_cost,
            rejected_candidates=rejected_candidates,
        )
