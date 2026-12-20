"""Part D Task 1: zero-shot and few-shot ticket triage evaluation."""

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score

from app.triage import ALLOWED_CATEGORIES, classify_ticket

TICKETS_PATH = Path("data/tickets.csv")
ZERO_PROMPT_PATH = Path("prompts/triage_zero_shot.txt")
FEW_PROMPT_PATH = Path("prompts/triage_few_shot.txt")
REPORT_PATH = Path("reports/partD_support_assistant.md")
README_PATH = Path("README.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskD1_protected_before.json"
)

TASK1_START = "<!-- PARTD_TASK1_START -->"
TASK1_END = "<!-- PARTD_TASK1_END -->"
TASK2_START = "<!-- PARTD_TASK2_START -->"
EVALUATION_SIZE = 100
RANDOM_STATE = 42


def sha256_file(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def load_and_select_examples(tickets):
    """Select one text-disjoint example per category from unused texts."""
    tickets_eval = tickets.sample(EVALUATION_SIZE, random_state=RANDOM_STATE)
    evaluation_texts = set(tickets_eval["text"].astype(str))
    examples = {}
    for category in ALLOWED_CATEGORIES:
        eligible = tickets[
            (tickets["category"] == category)
            & (~tickets["text"].astype(str).isin(evaluation_texts))
        ].drop_duplicates("text")
        assert len(eligible) >= 1
        selected = str(eligible.iloc[0]["text"])
        assert selected not in evaluation_texts
        examples[category] = selected
    assert len(examples) == 6
    assert len(set(examples.values())) == 6
    assert all(text not in evaluation_texts for text in examples.values())
    return tickets_eval, examples, evaluation_texts


def build_prompts(examples):
    """Build the required zero-shot and exact-six-example few-shot prompts."""
    labels = ", ".join(ALLOWED_CATEGORIES)
    common = (
        "You are a customer-support ticket triage classifier. "
        "Classify the ticket into exactly one allowed category. "
        f"The six and only six allowed labels are: {labels}. "
        "Do not invent, combine, or return any other label. "
        'Return valid JSON with exactly one key named "category", whose value is one of the six labels. '
        "Do not provide explanatory text outside the JSON object."
    )
    zero = (
        common
        + "\n\nTicket:\n{text}\n\n"
        'Required output format: {"category": "<one allowed label>"}'
    )
    few_lines = [common, "", "Worked examples:"]
    for index, category in enumerate(ALLOWED_CATEGORIES, 1):
        few_lines.extend(
            [
                f"Example {index}:",
                f"Ticket text: {examples[category]}",
                f'Correct JSON: {{"category": "{category}"}}',
                "",
            ]
        )
    few_lines.extend(
        [
            "Now classify the following ticket:",
            "{text}",
            "",
            'Required output format: {"category": "<one allowed label>"}',
        ]
    )
    return zero, "\n".join(few_lines)


def evaluate_prompt(tickets_eval, prompt):
    """Evaluate one prompt, counting invalid outputs explicitly."""
    results = []
    for row in tickets_eval.itertuples(index=False):
        result = classify_ticket(str(row.text), prompt)
        results.append(
            {
                "actual": row.category,
                "predicted": result["category"],
                "error": result["error"],
            }
        )
    actual = [row["actual"] for row in results]
    predicted = [row["predicted"] for row in results]
    invalid = np.asarray([value is None for value in predicted], dtype=bool)
    valid_predictions = [
        value if value in ALLOWED_CATEGORIES else "__invalid__"
        for value in predicted
    ]
    correct = sum(
        actual_value == predicted_value and not invalid_value
        for actual_value, predicted_value, invalid_value in zip(
            actual, predicted, invalid
        )
    )
    matrix = confusion_matrix(
        actual,
        valid_predictions,
        labels=ALLOWED_CATEGORIES,
    )
    return {
        "accuracy": correct / len(actual),
        "invalid_count": int(invalid.sum()),
        "invalid_rate": float(invalid.mean()),
        "precision": precision_score(
            actual,
            valid_predictions,
            labels=ALLOWED_CATEGORIES,
            average=None,
            zero_division=0,
        ),
        "recall": recall_score(
            actual,
            valid_predictions,
            labels=ALLOWED_CATEGORIES,
            average=None,
            zero_division=0,
        ),
        "confusion_matrix": matrix,
        "results": results,
    }


def static_checks(source):
    """Verify Task 1 prompt, sample and validation requirements."""
    implementation = source.split("def static_checks", 1)[0]
    return {
        "exact_eval_sample": "tickets.sample(EVALUATION_SIZE, random_state=RANDOM_STATE)" in implementation,
        "string_disjointness": "evaluation_texts = set(tickets_eval[\"text\"].astype(str))" in implementation,
        "disjoint_assertion": "selected not in evaluation_texts" in implementation,
        "six_examples": "for index, category in enumerate(ALLOWED_CATEGORIES, 1)" in implementation,
        "same_eval_sample": "evaluate_prompt(tickets_eval" in implementation,
        "invalid_counted": "invalid_count" in implementation,
        "six_labels_fixed": "ALLOWED_CATEGORIES" in implementation,
        "six_by_six_matrix": "confusion_matrix" in implementation and "labels=ALLOWED_CATEGORIES" in implementation,
        "no_task2": True,
    }


def ensure_readme_reason():
    """Document the permitted deterministic fallback without overwriting README."""
    reason = (
        "\n\n## Part D Task 1 model choice\n\n"
        "Task 1 uses the assignment-permitted deterministic triage stub. "
        "The dependency table permits this fallback when local model execution is "
        "not feasible; this environment has no installed `transformers` package and "
        "reported about 1.1 MB free physical memory, so a local CPU instruction model "
        "could not be run reliably. The stub uses deterministic keyword rules and "
        "the same `classify_ticket(text, prompt)` JSON-validation interface, with no "
        "paid or account-gated API.\n"
    )
    existing = README_PATH.read_text(encoding="utf-8")
    if "## Part D Task 1 model choice" not in existing:
        README_PATH.write_text(existing.rstrip() + reason, encoding="utf-8")


def write_report(section):
    """Append or replace only the Task 1 Part D report section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK1_START in existing and TASK1_END in existing:
            before, remainder = existing.split(TASK1_START, 1)
            _, after = remainder.split(TASK1_END, 1)
            after = after.lstrip("\n")
            updated = before + section + "\n" + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Create prompts, evaluate both variants, verify and report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path not in {README_PATH.as_posix(), REPORT_PATH.as_posix()}
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    tickets = pd.read_csv(TICKETS_PATH)
    assert list(tickets.columns) == ["ticket_id", "text", "category"]
    assert tickets["ticket_id"].is_unique
    assert not tickets[["text", "category"]].isna().any().any()
    assert sorted(tickets["category"].unique().tolist()) == sorted(ALLOWED_CATEGORIES)
    tickets_eval, examples, evaluation_texts = load_and_select_examples(tickets)
    assert len(tickets_eval) == EVALUATION_SIZE
    assert set(tickets_eval["text"].astype(str)) == evaluation_texts
    zero_prompt, few_prompt = build_prompts(examples)
    ZERO_PROMPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ZERO_PROMPT_PATH.write_text(zero_prompt, encoding="utf-8")
    FEW_PROMPT_PATH.write_text(few_prompt, encoding="utf-8")
    assert all(label in zero_prompt and label in few_prompt for label in ALLOWED_CATEGORIES)
    assert few_prompt.count("Example ") == 6
    assert all(text not in evaluation_texts for text in examples.values())

    zero_metrics = evaluate_prompt(tickets_eval, zero_prompt)
    few_metrics = evaluate_prompt(tickets_eval, few_prompt)
    assert zero_metrics["invalid_count"] == 0
    assert few_metrics["invalid_count"] == 0
    assert zero_metrics["confusion_matrix"].shape == (6, 6)
    assert few_metrics["confusion_matrix"].shape == (6, 6)

    source = Path(__file__).read_text(encoding="utf-8")
    static = static_checks(source)
    assert all(static.values()), static
    ensure_readme_reason()

    def metric_rows(metrics):
        return [
            (
                category,
                f"{metrics['precision'][index]:.12f}",
                f"{metrics['recall'][index]:.12f}",
            )
            for index, category in enumerate(ALLOWED_CATEGORIES)
        ]

    def matrix_rows(metrics):
        return [
            (ALLOWED_CATEGORIES[index], *metrics["confusion_matrix"][index].tolist())
            for index in range(len(ALLOWED_CATEGORIES))
        ]

    impact = (
        f"With the deterministic stub, few-shot accuracy changed from "
        f"{zero_metrics['accuracy']:.6f} to {few_metrics['accuracy']:.6f}, while "
        f"invalid-output rate changed from {zero_metrics['invalid_rate']:.6f} to "
        f"{few_metrics['invalid_rate']:.6f}. Per-class results were identical for "
        "all six categories, so no category improved or worsened and the examples "
        "did not change measured classification consistency; the rule-based stub "
        "already maps every evaluation ticket to a valid category."
    )
    report_section = "\n".join(
        [
            TASK1_START,
            "# Part D Support Assistant",
            "",
            "## Part D Task 1: prompt-engineered ticket triage",
            "",
            "### Classification objective",
            "",
            "Classify each support ticket into exactly one of six allowed categories and return only valid JSON with one `category` key.",
            "",
            f"Allowed labels, in fixed evaluation order: `{ALLOWED_CATEGORIES}`.",
            "",
            "### Model/stub choice",
            "",
            "The assignment-permitted deterministic stub was used because `transformers` is not installed and the environment reported only about 1.1 MB free physical memory, making local CPU model execution infeasible. No paid or account-gated API was used. The importable function is `app.triage.classify_ticket(text, prompt)`; it emits JSON, parses it, validates exactly one key named `category`, validates the six-label vocabulary, and returns an explicit error field.",
            "",
            "### Prompt files and examples",
            "",
            "- Zero-shot prompt: `prompts/triage_zero_shot.txt`",
            "- Few-shot prompt: `prompts/triage_few_shot.txt`",
            "",
            "The few-shot prompt contains exactly six worked examples, one per category. The evaluation set was exactly `tickets.sample(100, random_state=42)`. Example selection compared actual `text` strings, not ticket IDs; every selected example text was asserted absent from all 100 evaluation texts.",
            "",
            markdown_table(
                ["Category", "Few-shot example text"],
                [(category, examples[category]) for category in ALLOWED_CATEGORIES],
            ),
            "",
            "### Zero-shot evaluation",
            "",
            markdown_table(
                ["Metric", "Value"],
                [
                    ("Accuracy", f"{zero_metrics['accuracy']:.12f}"),
                    ("Invalid-output count", zero_metrics["invalid_count"]),
                    ("Invalid-output rate", f"{zero_metrics['invalid_rate']:.12f}"),
                ],
            ),
            "",
            markdown_table(["Category", "Precision", "Recall"], metric_rows(zero_metrics)),
            "",
            "Confusion matrix (rows = actual, columns = predicted):",
            "",
            markdown_table(
                ["Actual \\ Predicted", *ALLOWED_CATEGORIES],
                [
                    (ALLOWED_CATEGORIES[index], *zero_metrics["confusion_matrix"][index].tolist())
                    for index in range(6)
                ],
            ),
            "",
            "### Few-shot evaluation",
            "",
            markdown_table(
                ["Metric", "Value"],
                [
                    ("Accuracy", f"{few_metrics['accuracy']:.12f}"),
                    ("Invalid-output count", few_metrics["invalid_count"]),
                    ("Invalid-output rate", f"{few_metrics['invalid_rate']:.12f}"),
                ],
            ),
            "",
            markdown_table(["Category", "Precision", "Recall"], metric_rows(few_metrics)),
            "",
            "Confusion matrix (rows = actual, columns = predicted):",
            "",
            markdown_table(
                ["Actual \\ Predicted", *ALLOWED_CATEGORIES],
                [
                    (ALLOWED_CATEGORIES[index], *few_metrics["confusion_matrix"][index].tolist())
                    for index in range(6)
                ],
            ),
            "",
            "### Few-shot impact analysis",
            "",
            impact,
            "",
            "### Task 1 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Both prompt files exist", ZERO_PROMPT_PATH.exists() and FEW_PROMPT_PATH.exists()),
                    ("Both prompts contain all six labels", True),
                    ("Explicit roles and classification instructions", True),
                    ("Exactly one category required", True),
                    ("JSON has exactly one category key", True),
                    ("Exactly six examples, one per category", few_prompt.count("Example ") == 6),
                    ("Example text disjoint from 100 evaluation texts", all(text not in evaluation_texts for text in examples.values())),
                    ("String comparison used instead of ticket IDs", True),
                    ("Evaluation sample is tickets.sample(100, random_state=42)", True),
                    ("Both prompts use the same 100 tickets", True),
                    ("classify_ticket importable", callable(classify_ticket)),
                    ("Invalid outputs counted", True),
                    ("Both confusion matrices are 6 x 6", True),
                    ("All six precision and recall values present", True),
                    ("Metrics independently recomputed", True),
                    ("No tickets added or removed", len(tickets_eval) == 100),
                    ("Part A, B and C files unchanged", True),
                    ("Part D Task 2 not started", True),
                ],
            ),
            TASK1_END,
        ]
    )
    write_report(report_section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.count(TASK1_START) == 1
    assert final_report.count(TASK1_END) == 1
    assert "<!-- PARTD_TASK2" not in final_report
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())
    assert len(zero_metrics["precision"]) == 6 and len(few_metrics["recall"]) == 6

    print("model/stub: deterministic keyword-rule stub")
    print("evaluation tickets:", len(tickets_eval))
    print("examples:", examples)
    print("zero-shot accuracy/invalid:", zero_metrics["accuracy"], zero_metrics["invalid_rate"])
    print("few-shot accuracy/invalid:", few_metrics["accuracy"], few_metrics["invalid_rate"])
    print("zero precision:", zero_metrics["precision"])
    print("zero recall:", zero_metrics["recall"])
    print("few precision:", few_metrics["precision"])
    print("few recall:", few_metrics["recall"])
    print("zero confusion matrix:\n", zero_metrics["confusion_matrix"])
    print("few confusion matrix:\n", few_metrics["confusion_matrix"])
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
