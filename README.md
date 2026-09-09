# AI Model Gateway

A learning project building a production-style AI model gateway, step by step.

## Requirements

- Python 3.11+

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn app.main:app --reload
```

## Test

```bash
pytest
```

## Current status

Step 1: project scaffold with a single `GET /health` endpoint. No routing,
providers, or business logic yet — those arrive in later steps.
