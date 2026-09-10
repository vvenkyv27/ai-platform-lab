from app.models.schemas import Message
from app.services.token_estimator import estimate_input_tokens


def test_estimate_empty_messages():
    assert estimate_input_tokens([]) == 0


def test_estimate_single_message_exact_division():
    messages = [Message(role="user", content="a" * 8)]
    assert estimate_input_tokens(messages) == 2


def test_estimate_rounds_up():
    messages = [Message(role="user", content="a" * 9)]
    assert estimate_input_tokens(messages) == 3


def test_estimate_multiple_messages_sums_content():
    messages = [
        Message(role="system", content="a" * 4),
        Message(role="user", content="a" * 4),
        Message(role="assistant", content="a" * 4),
    ]
    # total 12 chars / 4 = 3
    assert estimate_input_tokens(messages) == 3


def test_estimate_short_content_still_rounds_up_to_one():
    messages = [Message(role="user", content="hi")]
    assert estimate_input_tokens(messages) == 1
