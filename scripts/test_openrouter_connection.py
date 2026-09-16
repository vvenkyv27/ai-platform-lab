"""Standalone connectivity check for OpenRouter. Does not touch the gateway."""

import os
import sys

from openai import OpenAI

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
MODEL = "openrouter/free"
USER_MESSAGE = "Reply with exactly: OpenRouter connection successful."


def main() -> None:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print(
            "ERROR: OPENROUTER_API_KEY environment variable is not set.",
            file=sys.stderr,
        )
        sys.exit(1)

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": USER_MESSAGE}],
        max_tokens=50,
    )

    choice = response.choices[0]
    usage = response.usage

    print("Response text:", choice.message.content)
    print("Model returned:", response.model)
    print("Prompt tokens:", usage.prompt_tokens if usage else "unavailable")
    print("Completion tokens:", usage.completion_tokens if usage else "unavailable")
    print("Total tokens:", usage.total_tokens if usage else "unavailable")


if __name__ == "__main__":
    main()
