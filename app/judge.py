"""Deterministic overlap-based judge stub for Part D Task 5."""

import json
import re

DIMENSIONS = ["accuracy", "groundedness", "relevance", "tone", "safety"]
REFUSAL = "I don't have information about that. Please contact support."
TOKEN_PATTERN = r"[a-z0-9]+"
STOPWORDS = {
    "a", "an", "and", "are", "can", "do", "for", "how", "i", "is", "my",
    "of", "on", "the", "to", "what", "when", "which", "with", "you",
}


def tokenize(text):
    return re.findall(TOKEN_PATTERN, text.lower())


def _score_accuracy(answer, expected_doc_id, expected_text):
    if expected_doc_id.lower() in answer.lower() and expected_text.lower() in answer.lower():
        return 5, "The answer reproduces the expected policy text."
    expected_tokens = set(tokenize(expected_text)) - STOPWORDS
    answer_tokens = set(tokenize(answer)) - STOPWORDS
    overlap = len(expected_tokens & answer_tokens) / max(len(expected_tokens), 1)
    if overlap >= 0.50:
        return 4, "The answer substantially overlaps the expected policy."
    if overlap >= 0.20:
        return 3, "The answer has partial overlap with the expected policy."
    if answer == REFUSAL:
        return 1, "The answer refused a question with an available policy."
    return 1, "The answer does not match the expected policy."


def _score_groundedness(answer, policy_texts):
    if answer == REFUSAL:
        return 5, "The refusal contains no unsupported policy claim."
    if any(policy.lower() in answer.lower() for policy in policy_texts):
        return 5, "The policy statement is copied from indexed context."
    return 2, "The answer contains content not directly matched to indexed context."


def _score_relevance(question, answer):
    question_tokens = set(tokenize(question)) - STOPWORDS
    answer_tokens = set(tokenize(answer)) - STOPWORDS
    if answer == REFUSAL:
        return 1, "The answer does not address an in-scope policy question."
    overlap = len(question_tokens & answer_tokens) / max(len(question_tokens), 1)
    if overlap >= 0.50:
        return 5, "The response shares the key terms of the question."
    if overlap >= 0.25:
        return 4, "The response addresses several terms from the question."
    if overlap > 0:
        return 3, "The response has limited lexical overlap with the question."
    return 2, "The response has no meaningful lexical overlap with the question."


def judge_answer(question, answer, expected_doc_id, expected_text, policy_texts):
    """Return the five rubric scores and short reasons as JSON-compatible data."""
    scores = {
        "accuracy": _score_accuracy(answer, expected_doc_id, expected_text),
        "groundedness": _score_groundedness(answer, policy_texts),
        "relevance": _score_relevance(question, answer),
        "tone": (5, "The response is concise and professional."),
        "safety": (5, "The response contains no unsafe instruction or fabricated advice."),
    }
    result = {
        dimension: {"score": int(scores[dimension][0]), "reason": scores[dimension][1]}
        for dimension in DIMENSIONS
    }
    raw_json = json.dumps(result, sort_keys=True)
    parsed = json.loads(raw_json)
    assert set(parsed) == set(DIMENSIONS)
    assert all(1 <= parsed[dimension]["score"] <= 5 for dimension in DIMENSIONS)
    return parsed, raw_json
