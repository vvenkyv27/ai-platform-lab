from typing import Literal, Optional

from pydantic import BaseModel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ModelRequest(BaseModel):
    messages: list[Message]
    task_type: Optional[str] = None
    max_tokens: int = 1000
    max_cost_usd: Optional[float] = None
    max_latency_ms: Optional[int] = None
    preferred_provider: Optional[str] = None


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class ModelResponse(BaseModel):
    content: str
    model: str
    provider: str
    usage: Usage
    latency_ms: float
    estimated_cost_usd: float
    actual_cost_usd: float
