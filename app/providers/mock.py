import time

from app.models.schemas import ModelRequest, ModelResponse, Usage
from app.providers.base import ModelProvider
from app.routing.catalog import ModelConfig
from app.services.cost import estimate_request_cost
from app.services.token_estimator import estimate_input_tokens

FAKE_OUTPUT_TOKENS = 25


class MockProvider(ModelProvider):
    provider_name = "mock"

    def invoke(self, request: ModelRequest, model_config: ModelConfig) -> ModelResponse:
        start = time.perf_counter()

        input_tokens = estimate_input_tokens(request.messages)
        output_tokens = FAKE_OUTPUT_TOKENS
        total_tokens = input_tokens + output_tokens

        content = (
            f"[mock:{model_config.model_id}] deterministic response to "
            f"{len(request.messages)} message(s)"
        )

        actual_cost_usd = (
            input_tokens * model_config.input_cost_per_million_tokens / 1_000_000
            + output_tokens * model_config.output_cost_per_million_tokens / 1_000_000
        )
        estimated_cost_usd = estimate_request_cost(
            request, model_config
        ).estimated_total_cost_usd

        latency_ms = (time.perf_counter() - start) * 1000

        return ModelResponse(
            content=content,
            model=model_config.model_id,
            provider=self.provider_name,
            usage=Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ),
            latency_ms=latency_ms,
            estimated_cost_usd=estimated_cost_usd,
            actual_cost_usd=actual_cost_usd,
        )
