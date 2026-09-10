from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel

from app.models.schemas import ModelRequest, ModelResponse
from app.providers.registry import ProviderNotFoundError, ProviderRegistry
from app.routing.catalog import ModelConfig
from app.routing.router import ModelRouter, NoEligibleModelError, RejectedCandidate

router = APIRouter()

model_router = ModelRouter()
provider_registry = ProviderRegistry()


class RoutingDebugInfo(BaseModel):
    selected_model: ModelConfig
    estimated_cost_usd: float
    rejected_candidates: list[RejectedCandidate]


class ChatDebugResponse(BaseModel):
    response: ModelResponse
    routing: RoutingDebugInfo


@router.post("/v1/chat", response_model=ChatDebugResponse)
def chat(request: ModelRequest) -> ChatDebugResponse:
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

    model_response = provider.invoke(request, routing_decision.selected_model)

    return ChatDebugResponse(
        response=model_response,
        routing=RoutingDebugInfo(
            selected_model=routing_decision.selected_model,
            estimated_cost_usd=routing_decision.estimated_cost.estimated_total_cost_usd,
            rejected_candidates=routing_decision.rejected_candidates,
        ),
    )
