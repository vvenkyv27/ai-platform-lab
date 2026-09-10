from app.providers.base import ModelProvider
from app.providers.mock import MockProvider


class ProviderNotFoundError(Exception):
    """Raised when a requested provider name is not registered."""


class ProviderRegistry:
    def __init__(self) -> None:
        self._providers: dict[str, ModelProvider] = {
            "mock": MockProvider(),
        }

    def get_provider(self, provider_name: str) -> ModelProvider:
        try:
            return self._providers[provider_name]
        except KeyError:
            raise ProviderNotFoundError(
                f"No provider registered for provider_name={provider_name!r}. "
                f"Registered providers: {sorted(self._providers)}"
            ) from None
