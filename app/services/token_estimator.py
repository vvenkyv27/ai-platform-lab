import math

from app.models.schemas import Message

# TEMPORARY: this is a rough, provider-agnostic approximation
# (character count / 4) used only until real tokenization is wired up.
# It will be replaced with provider/model-aware tokenization (e.g. tiktoken,
# a Bedrock/vLLM tokenizer) once we know which model is serving the request.
def estimate_input_tokens(messages: list[Message]) -> int:
    total_chars = sum(len(message.content) for message in messages)
    return math.ceil(total_chars / 4)
