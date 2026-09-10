import pytest
from pydantic import ValidationError

from app.models.schemas import Message, ModelRequest, ModelResponse, Usage


def test_message_valid_roles():
    for role in ("system", "user", "assistant"):
        msg = Message(role=role, content="hello")
        assert msg.role == role
        assert msg.content == "hello"


def test_message_invalid_role_rejected():
    with pytest.raises(ValidationError):
        Message(role="admin", content="hello")


def test_model_request_defaults():
    req = ModelRequest(messages=[Message(role="user", content="hi")])
    assert req.max_tokens == 1000
    assert req.task_type is None
    assert req.max_cost_usd is None
    assert req.max_latency_ms is None
    assert req.preferred_provider is None


def test_model_request_all_fields():
    req = ModelRequest(
        messages=[Message(role="user", content="hi")],
        task_type="summarization",
        max_tokens=500,
        max_cost_usd=0.05,
        max_latency_ms=2000,
        preferred_provider="bedrock",
    )
    assert req.task_type == "summarization"
    assert req.max_tokens == 500
    assert req.max_cost_usd == 0.05
    assert req.max_latency_ms == 2000
    assert req.preferred_provider == "bedrock"


def test_model_request_requires_messages():
    with pytest.raises(ValidationError):
        ModelRequest()


def test_usage_fields():
    usage = Usage(input_tokens=10, output_tokens=20, total_tokens=30)
    assert usage.total_tokens == 30


def test_model_response_valid():
    response = ModelResponse(
        content="Hello back!",
        model="claude-sonnet-5",
        provider="anthropic",
        usage=Usage(input_tokens=5, output_tokens=10, total_tokens=15),
        latency_ms=123.4,
        estimated_cost_usd=0.001,
        actual_cost_usd=0.0012,
    )
    assert response.model == "claude-sonnet-5"
    assert response.usage.total_tokens == 15


def test_model_response_requires_usage():
    with pytest.raises(ValidationError):
        ModelResponse(
            content="Hello back!",
            model="claude-sonnet-5",
            provider="anthropic",
            latency_ms=123.4,
            estimated_cost_usd=0.001,
            actual_cost_usd=0.0012,
        )
