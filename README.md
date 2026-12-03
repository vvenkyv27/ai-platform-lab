# AI Model Gateway

A learning project building a production-style AI model gateway, step by step.

The gateway accepts a provider-neutral chat request, picks a model from a
catalog based on the request's constraints (task type, provider preference,
cost budget), sends the request to that model's provider, and returns a
normalized response along with the routing decision.

## Requirements

- Python 3.11+
- An [OpenRouter](https://openrouter.ai) API key (only for the OpenRouter
  provider and connectivity script; the mock provider needs none)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To use OpenRouter, export your key:

```bash
export OPENROUTER_API_KEY=sk-or-...
```

## Run

```bash
uvicorn app.main:app --reload
```

Interactive API docs are served at <http://localhost:8000/docs>.

## Test

```bash
pytest
```

The test suite is fully offline: the OpenRouter provider tests mock the HTTP
client, so no API key is needed.

To check real connectivity to OpenRouter (outside the gateway):

```bash
python scripts/test_openrouter_connection.py
```

## API

### `GET /health`

```json
{"status": "ok"}
```

### `POST /v1/chat`

Request body (`ModelRequest`):

| Field                | Type                | Default | Description                                              |
| -------------------- | ------------------- | ------- | -------------------------------------------------------- |
| `messages`           | list of `{role, content}` | —  | `role` is `system`, `user`, or `assistant`               |
| `task_type`          | string, optional    | `null`  | Only models that list this task type are eligible        |
| `max_tokens`         | int                 | `1000`  | Output token cap; also used for worst-case cost estimate |
| `max_cost_usd`       | float, optional     | `null`  | Reject models whose estimated cost exceeds this          |
| `max_latency_ms`     | int, optional       | `null`  | Accepted but not yet enforced                            |
| `preferred_provider` | string, optional    | `null`  | Only models from this provider are eligible              |

Example:

```bash
curl -s localhost:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{
        "messages": [{"role": "user", "content": "Is this spam?"}],
        "task_type": "classification",
        "max_cost_usd": 0.001
      }'
```

Response:

```json
{
  "response": {
    "content": "[mock:mock-small] deterministic response to 1 message(s)",
    "model": "mock-small",
    "provider": "mock",
    "usage": {"input_tokens": 4, "output_tokens": 25, "total_tokens": 29},
    "latency_ms": 0.01,
    "estimated_cost_usd": 0.0002004,
    "actual_cost_usd": 0.0000054
  },
  "routing": {
    "selected_model": { "model_id": "mock-small", "provider": "mock", "...": "..." },
    "estimated_cost_usd": 0.0002004,
    "rejected_candidates": [
      {"model_id": "mock-large", "reason": "unsupported_task_type", "estimated_cost_usd": null},
      {"model_id": "mock-medium", "reason": "exceeds_cost_budget", "estimated_cost_usd": 0.003004}
    ]
  }
}
```

The `routing` block is development/debug metadata and exposes why each
candidate was rejected.

Errors:

- `422` — no model satisfies the request's constraints (or the body is invalid)
- `500` — the selected model's provider isn't registered

## How routing works

`ModelRouter` (`app/routing/router.py`) evaluates every model in
`MODEL_CATALOG` in two passes. The first pass applies the cheap filters to
every model, and the second pass checks cost for the models that are left. So
in `rejected_candidates`, filter rejections come before budget rejections:

1. **Task type** — rejected as `unsupported_task_type` if `task_type` is set
   and the model doesn't support it.
2. **Provider** — rejected as `provider_mismatch` if `preferred_provider` is
   set and doesn't match.
3. **Cost budget** — the request's cost is estimated (input tokens + full
   `max_tokens` of output, priced from the catalog); rejected as
   `exceeds_cost_budget` if it's over `max_cost_usd`.
4. **Selection** — among survivors, the model with the highest
   `quality_score` wins.

## Project layout

```
app/
  main.py                    FastAPI app, GET /health
  api/routes.py              POST /v1/chat: route → resolve provider → invoke
  models/schemas.py          Message, ModelRequest, ModelResponse, Usage
  routing/catalog.py         ModelConfig and MODEL_CATALOG
  routing/router.py          ModelRouter, RoutingDecision, RejectedCandidate
  providers/base.py          ModelProvider abstract base class
  providers/mock.py          MockProvider: deterministic fake responses
  providers/openrouter.py    OpenRouterProvider: OpenAI-compatible client to OpenRouter
  providers/registry.py      ProviderRegistry: provider name → instance
  services/cost.py           Pre-request cost estimation
  services/token_estimator.py  Temporary chars/4 token estimate
scripts/
  test_openrouter_connection.py  Standalone OpenRouter smoke test
tests/                       pytest suite (offline)
```

### Model catalog

| Model         | Provider | Task types                                   | $/M in | $/M out | Latency | Quality |
| ------------- | -------- | -------------------------------------------- | -----: | ------: | ------- | ------: |
| `mock-small`  | mock     | classification, simple-qa                    |   0.10 |    0.20 | low     |       1 |
| `mock-medium` | mock     | classification, simple-qa, reasoning-medium  |   1.00 |    3.00 | medium  |       2 |
| `mock-large`  | mock     | reasoning-medium, reasoning-high             |   5.00 |   15.00 | high    |       3 |

### Providers

- **`mock`** — returns a deterministic string and a fixed 25 output tokens.
  Registered in `ProviderRegistry` and used by every catalog model today.
- **`openrouter`** — calls OpenRouter via the `openai` SDK, using real token
  usage from the response. For routing aliases such as `openrouter/free` or
  `openrouter/auto`, `response.model` reports the model OpenRouter actually
  used. Requires `OPENROUTER_API_KEY`.

## Current status

Done:

- Normalized request/response schemas
- Model catalog, cost estimation, and constraint-based router with rejection reasons
- Provider abstraction, mock provider, and provider registry
- End-to-end `POST /v1/chat` with routing debug metadata
- `OpenRouterProvider` implementation and standalone connectivity script

Not yet done:

- `OpenRouterProvider` isn't registered in `ProviderRegistry` and no
  OpenRouter models are in the catalog, so `/v1/chat` still only serves mock
  models.
- Provider errors (e.g. `OpenRouterProviderError`) aren't mapped to HTTP
  responses yet.
- `max_latency_ms` is accepted but not used in routing; `latency_class` isn't
  used for tie-breaking.
- Token counts are estimated as characters ÷ 4; real tokenization comes later.
- OpenRouter `actual_cost_usd` uses static catalog pricing rather than
  provider-reported cost, which is inaccurate for routing aliases.
- The API key is read straight from the environment; a `SecretProvider`
  abstraction is planned.
