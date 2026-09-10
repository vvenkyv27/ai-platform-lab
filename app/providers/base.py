from abc import ABC, abstractmethod

from app.models.schemas import ModelRequest, ModelResponse
from app.routing.catalog import ModelConfig


class ModelProvider(ABC):
    provider_name: str

    @abstractmethod
    def invoke(self, request: ModelRequest, model_config: ModelConfig) -> ModelResponse:
        raise NotImplementedError
