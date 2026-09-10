from app.routing.catalog import MODEL_CATALOG


def test_catalog_contains_all_three_models():
    assert set(MODEL_CATALOG.keys()) == {"mock-small", "mock-medium", "mock-large"}


def test_supported_task_types_are_correct():
    assert MODEL_CATALOG["mock-small"].supported_task_types == [
        "classification",
        "simple-qa",
    ]
    assert MODEL_CATALOG["mock-medium"].supported_task_types == [
        "classification",
        "simple-qa",
        "reasoning-medium",
    ]
    assert MODEL_CATALOG["mock-large"].supported_task_types == [
        "reasoning-medium",
        "reasoning-high",
    ]


def test_pricing_data_can_be_retrieved():
    small = MODEL_CATALOG["mock-small"]
    assert small.input_cost_per_million_tokens == 0.10
    assert small.output_cost_per_million_tokens == 0.20

    medium = MODEL_CATALOG["mock-medium"]
    assert medium.input_cost_per_million_tokens == 1.00
    assert medium.output_cost_per_million_tokens == 3.00

    large = MODEL_CATALOG["mock-large"]
    assert large.input_cost_per_million_tokens == 5.00
    assert large.output_cost_per_million_tokens == 15.00
