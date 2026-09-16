from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from openai import APIError

from app.models.schemas import Message, ModelRequest
from app.providers.base import ModelProvider
from app.providers.openrouter import OpenRouterProvider, OpenRouterProviderError
from app.routing.catalog import MODEL_CATALOG


def _make_completion(
    content="hello", prompt_tokens=10, completion_tokens=5, total_tokens=15, model=None
):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        model=model,
    )


@pytest.fixture(autouse=True)
def openrouter_api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


@pytest.fixture
def mock_openai_client():
    with patch("app.providers.openrouter.OpenAI") as mock_openai_cls:
        client = MagicMock()
        mock_openai_cls.return_value = client
        yield client


def test_openrouter_provider_is_a_model_provider(mock_openai_client):
    provider = OpenRouterProvider()
    assert isinstance(provider, ModelProvider)
    assert provider.provider_name == "openrouter"


def test_missing_api_key_raises_provider_error(monkeypatch, mock_openai_client):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    with pytest.raises(OpenRouterProviderError):
        OpenRouterProvider()


def test_init_uses_openrouter_base_url(mock_openai_client):
    with patch("app.providers.openrouter.OpenAI") as mock_openai_cls:
        mock_openai_cls.return_value = MagicMock()
        OpenRouterProvider()
        mock_openai_cls.assert_called_once_with(
            base_url="https://openrouter.ai/api/v1", api_key="test-key"
        )


def test_invoke_translates_messages_into_openai_format(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = _make_completion()
    provider = OpenRouterProvider()
    request = ModelRequest(
        messages=[
            Message(role="system", content="be terse"),
            Message(role="user", content="hello there"),
        ],
        max_tokens=42,
    )
    model_config = MODEL_CATALOG["mock-small"]

    provider.invoke(request, model_config)

    mock_openai_client.chat.completions.create.assert_called_once_with(
        model=model_config.model_id,
        messages=[
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hello there"},
        ],
        max_tokens=42,
    )


def test_invoke_uses_model_config_model_id_not_hardcoded(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = _make_completion()
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-large"]

    response = provider.invoke(request, model_config)

    assert response.model == "mock-large"
    called_kwargs = mock_openai_client.chat.completions.create.call_args.kwargs
    assert called_kwargs["model"] == "mock-large"


def test_invoke_returns_normalized_response_with_actual_usage(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = _make_completion(
        content="a response", prompt_tokens=100, completion_tokens=50, total_tokens=150
    )
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-large"]

    response = provider.invoke(request, model_config)

    assert response.content == "a response"
    assert response.provider == "openrouter"
    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 50
    assert response.usage.total_tokens == 150


def test_invoke_calculates_actual_cost_from_real_usage(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = _make_completion(
        prompt_tokens=100, completion_tokens=50, total_tokens=150
    )
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-large"]

    response = provider.invoke(request, model_config)

    expected_cost = (
        100 * model_config.input_cost_per_million_tokens / 1_000_000
        + 50 * model_config.output_cost_per_million_tokens / 1_000_000
    )
    assert response.actual_cost_usd == expected_cost


def test_invoke_uses_completion_model_when_present(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = _make_completion(
        model="openai/gpt-4o-mini"
    )
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]

    response = provider.invoke(request, model_config)

    assert response.model == "openai/gpt-4o-mini"


def test_invoke_falls_back_to_requested_model_id_when_completion_model_missing(
    mock_openai_client,
):
    mock_openai_client.chat.completions.create.return_value = _make_completion(model=None)
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]

    response = provider.invoke(request, model_config)

    assert response.model == "mock-small"


def test_invoke_returns_nonnegative_latency(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = _make_completion()
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]

    response = provider.invoke(request, model_config)

    assert response.latency_ms >= 0


def test_invoke_wraps_api_errors(mock_openai_client):
    mock_openai_client.chat.completions.create.side_effect = APIError(
        message="boom", request=MagicMock(), body=None
    )
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]

    with pytest.raises(OpenRouterProviderError) as exc_info:
        provider.invoke(request, model_config)

    assert "test-key" not in str(exc_info.value)


def test_invoke_raises_when_no_choices_returned(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[], usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1, total_tokens=2)
    )
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]

    with pytest.raises(OpenRouterProviderError):
        provider.invoke(request, model_config)


def test_invoke_raises_when_usage_missing(mock_openai_client):
    mock_openai_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
        usage=None,
    )
    provider = OpenRouterProvider()
    request = ModelRequest(messages=[Message(role="user", content="hi")])
    model_config = MODEL_CATALOG["mock-small"]

    with pytest.raises(OpenRouterProviderError):
        provider.invoke(request, model_config)
