from typing import Literal

from pydantic import BaseModel


class ModelConfig(BaseModel):
    model_id: str
    provider: str
    supported_task_types: list[str]
    input_cost_per_million_tokens: float
    output_cost_per_million_tokens: float
    latency_class: Literal["low", "medium", "high"]
    quality_score: int


MODEL_CATALOG: dict[str, ModelConfig] = {
    "mock-small": ModelConfig(
        model_id="mock-small",
        provider="mock",
        supported_task_types=["classification", "simple-qa"],
        input_cost_per_million_tokens=0.10,
        output_cost_per_million_tokens=0.20,
        latency_class="low",
        quality_score=1,
    ),
    "mock-medium": ModelConfig(
        model_id="mock-medium",
        provider="mock",
        supported_task_types=["classification", "simple-qa", "reasoning-medium"],
        input_cost_per_million_tokens=1.00,
        output_cost_per_million_tokens=3.00,
        latency_class="medium",
        quality_score=2,
    ),
    "mock-large": ModelConfig(
        model_id="mock-large",
        provider="mock",
        supported_task_types=["reasoning-medium", "reasoning-high"],
        input_cost_per_million_tokens=5.00,
        output_cost_per_million_tokens=15.00,
        latency_class="high",
        quality_score=3,
    ),
}
