from fastapi import APIRouter, HTTPException, status

from app.models.schemas import ModelRequest, ModelResponse
from app.providers.registry import ProviderNotFoundError, ProviderRegistry
from app.routing.router import ModelRouter, NoEligibleModelError

router = APIRouter()

model_router = ModelRouter()
provider_registry = ProviderRegistry()


@router.post("/v1/chat", response_model=ModelResponse)
def chat(request: ModelRequest) -> ModelResponse:
    try:
        routing_decision = model_router.route(request)
    except NoEligibleModelError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc

    try:
        provider = provider_registry.get_provider(
            routing_decision.selected_model.provider
        )
    except ProviderNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)
        ) from exc

    return provider.invoke(request, routing_decision.selected_model)
