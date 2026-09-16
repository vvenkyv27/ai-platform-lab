import os
import time

from openai import OpenAI, OpenAIError

from app.models.schemas import Message, ModelRequest, ModelResponse, Usage
from app.providers.base import ModelProvider
from app.routing.catalog import ModelConfig
from app.services.cost import estimate_request_cost

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterProviderError(Exception):
    """Raised when the OpenRouter API call fails or returns an unusable response."""


class OpenRouterProvider(ModelProvider):
    provider_name = "openrouter"

    def __init__(self) -> None:
        # TODO: credential retrieval will later be abstracted behind a
        # SecretProvider for production deployments. For now we read the
        # API key directly from the environment.
        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise OpenRouterProviderError(
                "OPENROUTER_API_KEY environment variable is not set."
            )

        self._client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

    def invoke(self, request: ModelRequest, model_config: ModelConfig) -> ModelResponse:
        start = time.perf_counter()

        try:
            completion = self._client.chat.completions.create(
                model=model_config.model_id,
                messages=[self._to_openai_message(message) for message in request.messages],
                max_tokens=request.max_tokens,
            )
        except OpenAIError as exc:
            raise OpenRouterProviderError(
                f"OpenRouter request failed for model={model_config.model_id!r}: {exc}"
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000

        if not completion.choices:
            raise OpenRouterProviderError(
                f"OpenRouter returned no choices for model={model_config.model_id!r}."
            )

        content = completion.choices[0].message.content or ""

        usage = completion.usage
        if usage is None:
            raise OpenRouterProviderError(
                f"OpenRouter response did not include token usage for "
                f"model={model_config.model_id!r}."
            )
        input_tokens = usage.prompt_tokens
        output_tokens = usage.completion_tokens
        total_tokens = usage.total_tokens

        # TODO: this uses static ModelConfig pricing, which is acceptable
        # temporarily for fixed models. For OpenRouter routing aliases
        # (e.g. openrouter/free, openrouter/auto), actual cost should later
        # come from OpenRouter/provider-reported accounting rather than
        # static catalog pricing, since the model actually used can vary.
        actual_cost_usd = (
            input_tokens * model_config.input_cost_per_million_tokens / 1_000_000
            + output_tokens * model_config.output_cost_per_million_tokens / 1_000_000
        )
        estimated_cost_usd = estimate_request_cost(
            request, model_config
        ).estimated_total_cost_usd

        return ModelResponse(
            content=content,
            model=completion.model or model_config.model_id,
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

    @staticmethod
    def _to_openai_message(message: Message) -> dict:
        return {"role": message.role, "content": message.content}
