from pydantic import BaseModel

from app.models.schemas import ModelRequest
from app.routing.catalog import ModelConfig
from app.services.token_estimator import estimate_input_tokens


class CostEstimate(BaseModel):
    estimated_input_tokens: int
    max_output_tokens: int
    estimated_input_cost_usd: float
    estimated_output_cost_usd: float
    estimated_total_cost_usd: float


def estimate_request_cost(
    request: ModelRequest, model_config: ModelConfig
) -> CostEstimate:
    estimated_input_tokens = estimate_input_tokens(request.messages)
    max_output_tokens = request.max_tokens

    input_cost = (
        estimated_input_tokens * model_config.input_cost_per_million_tokens / 1_000_000
    )
    output_cost = (
        max_output_tokens * model_config.output_cost_per_million_tokens / 1_000_000
    )

    return CostEstimate(
        estimated_input_tokens=estimated_input_tokens,
        max_output_tokens=max_output_tokens,
        estimated_input_cost_usd=input_cost,
        estimated_output_cost_usd=output_cost,
        estimated_total_cost_usd=input_cost + output_cost,
    )
