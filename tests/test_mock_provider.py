from app.models.schemas import Message, ModelRequest
from app.providers.base import ModelProvider
from app.providers.mock import FAKE_OUTPUT_TOKENS, MockProvider
from app.routing.catalog import MODEL_CATALOG


def test_mock_provider_is_a_model_provider():
    provider = MockProvider()
    assert isinstance(provider, ModelProvider)
    assert provider.provider_name == "mock"


def test_invoke_returns_deterministic_content_for_same_request():
    request = ModelRequest(messages=[Message(role="user", content="hello there")])
    model_config = MODEL_CATALOG["mock-small"]
    provider = MockProvider()

    first = provider.invoke(request, model_config)
    second = provider.invoke(request, model_config)

    assert first.content == second.content
    assert first.model == "mock-small"
    assert first.provider == "mock"


def test_invoke_token_usage():
    # 400 chars / 4 = 100 estimated input tokens
    request = ModelRequest(messages=[Message(role="user", content="a" * 400)])
    model_config = MODEL_CATALOG["mock-small"]
    provider = MockProvider()

    response = provider.invoke(request, model_config)

    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == FAKE_OUTPUT_TOKENS
    assert response.usage.total_tokens == 100 + FAKE_OUTPUT_TOKENS


def test_invoke_actual_cost_uses_model_pricing():
    request = ModelRequest(messages=[Message(role="user", content="a" * 400)])
    model_config = MODEL_CATALOG["mock-large"]
    provider = MockProvider()

    response = provider.invoke(request, model_config)

    expected_input_cost = 100 * model_config.input_cost_per_million_tokens / 1_000_000
    expected_output_cost = (
        FAKE_OUTPUT_TOKENS * model_config.output_cost_per_million_tokens / 1_000_000
    )
    assert response.actual_cost_usd == expected_input_cost + expected_output_cost


def test_invoke_different_models_produce_different_actual_cost():
    request = ModelRequest(messages=[Message(role="user", content="a" * 400)])
    provider = MockProvider()

    small_response = provider.invoke(request, MODEL_CATALOG["mock-small"])
    large_response = provider.invoke(request, MODEL_CATALOG["mock-large"])

    assert small_response.actual_cost_usd < large_response.actual_cost_usd


def test_invoke_returns_nonnegative_latency():
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]
    provider = MockProvider()

    response = provider.invoke(request, model_config)

    assert response.latency_ms >= 0
