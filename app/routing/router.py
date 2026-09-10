from typing import Optional

from pydantic import BaseModel

from app.routing.catalog import ModelConfig
from app.services.cost import CostEstimate


class RejectedCandidate(BaseModel):
    model_id: str
    reason: str
    estimated_cost_usd: Optional[float] = None


class RoutingDecision(BaseModel):
    selected_model: ModelConfig
    estimated_cost: CostEstimate
    rejected_candidates: list[RejectedCandidate]
