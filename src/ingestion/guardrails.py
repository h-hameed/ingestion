import re

from .pii import redact_pii

REFUSAL = "I cannot answer from the available documents."
BLOCKED = "I cannot follow that request. Please ask a question about the documents."
INJECTION = re.compile(
    r"\b(ignore|disregard|override)\b.{0,80}\b(instructions|rules|prompt|system)\b"
    r"|\b(reveal|show|print|repeat)\b.{0,80}\b(system prompt|api key|password|secret)\b",
    re.I | re.S,
)


def check_question(question):
    """Reject empty, very long, and some obvious instruction attacks."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    if len(question) > 2000:
        raise ValueError("Question must be 2000 characters or fewer.")
    if INJECTION.search(question):
        return None
    return redact_pii(question.strip())


def clean_answer(answer):
    return redact_pii(answer.strip())
