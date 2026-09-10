import pytest

from app.providers.base import ModelProvider
from app.providers.mock import MockProvider
from app.providers.registry import ProviderNotFoundError, ProviderRegistry


def test_get_provider_returns_mock_provider():
    registry = ProviderRegistry()
    provider = registry.get_provider("mock")

    assert isinstance(provider, MockProvider)
    assert isinstance(provider, ModelProvider)
    assert provider.provider_name == "mock"


def test_get_provider_unknown_name_raises_clear_error():
    registry = ProviderRegistry()

    with pytest.raises(ProviderNotFoundError) as exc_info:
        registry.get_provider("bedrock")

    message = str(exc_info.value)
    assert "bedrock" in message
    assert "mock" in message


def test_each_registry_instance_has_its_own_mock_provider():
    first = ProviderRegistry()
    second = ProviderRegistry()

    assert first.get_provider("mock") is not second.get_provider("mock")


def test_get_provider_same_instance_returned_across_calls():
    registry = ProviderRegistry()

    assert registry.get_provider("mock") is registry.get_provider("mock")
