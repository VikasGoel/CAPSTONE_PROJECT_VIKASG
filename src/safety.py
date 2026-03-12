"""
safety.py — Task 9
Input validation, output guardrails, and hallucination-reduction helpers.
"""

import re
import logging
from typing import Tuple

from src.config import MAX_QUERY_LENGTH

logger = logging.getLogger(__name__)

# ── Banned Patterns ───────────────────────────────────────────────────────────
# Simple heuristic list; extend as needed.
_UNSAFE_PATTERNS = [
    r"\b(ignore previous instructions|jailbreak|bypass|pretend you are)\b",
    r"\b(drop table|delete from|exec\(|eval\(|__import__)\b",
    r"<script.*?>",
]

_COMPILED_PATTERNS = [
    re.compile(p, re.IGNORECASE) for p in _UNSAFE_PATTERNS
]


# ── Public API ────────────────────────────────────────────────────────────────

def validate_query(query: str) -> Tuple[bool, str]:
    """
    Validate user input before sending it to the RAG pipeline or agents.

    Returns
    -------
    (is_valid, error_message)
    If is_valid is True, error_message is an empty string.
    """
    if not query or not query.strip():
        return False, "Query cannot be empty."

    if len(query) > MAX_QUERY_LENGTH:
        return False, (
            f"Query is too long ({len(query)} characters). "
            f"Maximum allowed: {MAX_QUERY_LENGTH}."
        )

    for pattern in _COMPILED_PATTERNS:
        if pattern.search(query):
            logger.warning("Potentially unsafe query blocked: %s", query[:80])
            return False, (
                "Your query contains content that cannot be processed. "
                "Please rephrase your question."
            )

    return True, ""


def sanitise_query(query: str) -> str:
    """Strip leading/trailing whitespace and collapse internal whitespace."""
    query = query.strip()
    query = re.sub(r"\s{2,}", " ", query)
    return query


def check_answer_quality(answer: str) -> Tuple[bool, str]:
    """
    Basic post-generation quality check on the LLM's answer.

    Returns (passed, warning_message).
    """
    if not answer or len(answer.strip()) < 10:
        return False, "The model returned an empty or very short answer."

    uncertainty_phrases = [
        "i don't know",
        "i cannot answer",
        "as an ai language model",
        "i'm just an ai",
    ]
    lower = answer.lower()
    for phrase in uncertainty_phrases:
        if phrase in lower:
            logger.info("Answer contains generic AI disclaimer: '%s'", phrase)
            return True, f"Note: The answer contains a generic AI disclaimer ('{phrase}')."

    return True, ""


def format_safe_error(exc: Exception) -> str:
    """
    Return a user-friendly error message without leaking internal details.
    """
    msg = str(exc)

    if "quota" in msg.lower() or "rate" in msg.lower():
        return (
            "API rate limit reached. Please wait a moment and try again, "
            "or check your Google API quota."
        )
    if "api key" in msg.lower() or "authentication" in msg.lower():
        return (
            "Invalid or missing API key. Please check your .env file and "
            "ensure GOOGLE_API_KEY is set correctly."
        )
    if "timeout" in msg.lower():
        return "The request timed out. Please try again."

    # Generic fallback – don't expose the raw exception
    logger.error("Unhandled error: %s", exc)
    return "An unexpected error occurred. Please try again or contact support."
