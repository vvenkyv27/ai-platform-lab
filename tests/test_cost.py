from app.models.schemas import Message, ModelRequest
from app.routing.catalog import MODEL_CATALOG
from app.services.cost import estimate_request_cost


def test_estimate_request_cost_mock_small():
    request = ModelRequest(
        messages=[Message(role="user", content="a" * 400)],  # 100 tokens
        max_tokens=1000,
    )
    model_config = MODEL_CATALOG["mock-small"]

    estimate = estimate_request_cost(request, model_config)

    assert estimate.estimated_input_tokens == 100
    assert estimate.max_output_tokens == 1000
    # input: 100 * 0.10 / 1_000_000
    assert estimate.estimated_input_cost_usd == 100 * 0.10 / 1_000_000
    # output: 1000 * 0.20 / 1_000_000
    assert estimate.estimated_output_cost_usd == 1000 * 0.20 / 1_000_000
    assert estimate.estimated_total_cost_usd == (
        estimate.estimated_input_cost_usd + estimate.estimated_output_cost_usd
    )


def test_estimate_request_cost_mock_large_uses_higher_pricing():
    request = ModelRequest(
        messages=[Message(role="user", content="a" * 400)],  # 100 tokens
        max_tokens=500,
    )
    model_config = MODEL_CATALOG["mock-large"]

    estimate = estimate_request_cost(request, model_config)

    assert estimate.estimated_input_tokens == 100
    assert estimate.max_output_tokens == 500
    assert estimate.estimated_input_cost_usd == 100 * 5.00 / 1_000_000
    assert estimate.estimated_output_cost_usd == 500 * 15.00 / 1_000_000
    assert estimate.estimated_total_cost_usd == (
        estimate.estimated_input_cost_usd + estimate.estimated_output_cost_usd
    )


def test_estimate_request_cost_zero_content():
    request = ModelRequest(messages=[Message(role="user", content="")], max_tokens=0)
    model_config = MODEL_CATALOG["mock-medium"]

    estimate = estimate_request_cost(request, model_config)

    assert estimate.estimated_input_tokens == 0
    assert estimate.max_output_tokens == 0
    assert estimate.estimated_input_cost_usd == 0
    assert estimate.estimated_output_cost_usd == 0
    assert estimate.estimated_total_cost_usd == 0


def test_estimate_request_cost_multiple_messages_sum_before_pricing():
    request = ModelRequest(
        messages=[
            Message(role="system", content="a" * 40),
            Message(role="user", content="a" * 360),
        ],  # total 400 chars -> 100 tokens
        max_tokens=200,
    )
    model_config = MODEL_CATALOG["mock-medium"]

    estimate = estimate_request_cost(request, model_config)

    assert estimate.estimated_input_tokens == 100
    assert estimate.estimated_input_cost_usd == 100 * 1.00 / 1_000_000
    assert estimate.estimated_output_cost_usd == 200 * 3.00 / 1_000_000
