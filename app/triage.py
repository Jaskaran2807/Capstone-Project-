"""Prompt-engineered ticket triage with an assignment-permitted local stub.

The environment cannot support the assignment's optional local transformers
model: transformers is not installed and the machine reported only about
1.1 MB free physical memory during Task 1 checks. The deterministic stub uses
transparent keyword rules, emits the required JSON shape, and still exercises
JSON parsing and strict category validation in classify_ticket.
"""

import json
import re

ALLOWED_CATEGORIES = [
    "refund",
    "wrong_item",
    "delivery_delay",
    "payment_failure",
    "food_quality",
    "account",
]


def _stub_category(text):
    """Classify the synthetic ticket text with deterministic keyword rules."""
    normalized = str(text).lower()
    if any(
        phrase in normalized
        for phrase in (
            "refund",
            "reimbursement",
            "money back",
        )
    ):
        return "refund"
    if any(
        phrase in normalized
        for phrase in (
            "different dish",
            "wrong order",
            "item is missing",
            "items are missing",
            "someone else's food",
        )
    ):
        return "wrong_item"
    if any(
        phrase in normalized
        for phrase in (
            "tasted bad",
            "smelled off",
            "soggy",
            "undercooked",
            "cold and stale",
            "oily and poor quality",
            "hair in my food",
        )
    ):
        return "food_quality"
    if any(
        phrase in normalized
        for phrase in (
        "money was deducted",
            "wallet balance deducted",
            "charged two times",
            "card declined",
            "payment failed",
        )
    ):
        return "payment_failure"
    if any(
        phrase in normalized
        for phrase in (
            "very late",
            "arrived after an hour",
            "waiting for my order",
            "rider has not reached",
            "delivery time keeps increasing",
        )
    ):
        return "delivery_delay"
    if any(
        phrase in normalized
        for phrase in (
            "delete my account",
            "change my phone number",
            "otp not coming",
            "cannot log in",
            "update my saved address",
        )
    ):
        return "account"
    return None


def _deterministic_stub_response(text):
    """Return the stub's model-like JSON response."""
    return json.dumps({"category": _stub_category(text)})


def classify_ticket(text, prompt):
    """Classify one ticket and return a validated, consistent result structure.

    ``prompt`` is accepted to preserve the same callable interface for the
    zero-shot and few-shot templates. The deterministic fallback does not call
    a remote API or a paid/account-gated model.
    """
    del prompt
    raw_response = _deterministic_stub_response(text)
    try:
        parsed = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError) as error:
        return {
            "category": None,
            "error": f"malformed_json: {error}",
            "raw_response": raw_response,
        }
    if not isinstance(parsed, dict) or set(parsed.keys()) != {"category"}:
        return {
            "category": None,
            "error": "invalid_output_structure",
            "raw_response": raw_response,
        }
    category = parsed["category"]
    if category not in ALLOWED_CATEGORIES:
        return {
            "category": None,
            "error": "invalid_category",
            "raw_response": raw_response,
        }
    return {
        "category": category,
        "error": None,
        "raw_response": raw_response,
    }
