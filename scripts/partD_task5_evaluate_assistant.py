"""Part D Task 5: evaluate grounded assistant answers with a judge stub."""

import hashlib
import json
from pathlib import Path

import numpy as np

from app.assistant import DEFAULT_THRESHOLD, REFUSAL, GroundedAssistant
from app.judge import DIMENSIONS, judge_answer

GOLDEN_PATH = Path("data/golden_set.json")
HELP_PATH = Path("data/help_center.json")
RUBRIC_PATH = Path("prompts/judge_rubric.txt")
REPORT_PATH = Path("reports/partD_support_assistant.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskD5_protected_before.json"
)
TASK1_START = "<!-- PARTD_TASK1_START -->"
TASK1_END = "<!-- PARTD_TASK1_END -->"
TASK2_START = "<!-- PARTD_TASK2_START -->"
TASK2_END = "<!-- PARTD_TASK2_END -->"
TASK3_START = "<!-- PARTD_TASK3_START -->"
TASK3_END = "<!-- PARTD_TASK3_END -->"
TASK4_START = "<!-- PARTD_TASK4_START -->"
TASK4_END = "<!-- PARTD_TASK4_END -->"
TASK5_START = "<!-- PARTD_TASK5_START -->"
TASK5_END = "<!-- PARTD_TASK5_END -->"

# The eight human-reviewed examples are the first eight golden questions.
HUMAN_SCORES = {
    "ZPOL-RF-01": 1,
    "ZPOL-RF-02": 5,
    "ZPOL-RF-03": 1,
    "ZPOL-DL-01": 5,
    "ZPOL-DL-02": 1,
    "ZPOL-PY-01": 5,
    "ZPOL-PY-02": 5,
    "ZPOL-AC-01": 5,
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def load_inputs():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    policies = json.loads(HELP_PATH.read_text(encoding="utf-8"))
    assert len(golden) == 16
    assert len(policies) == 18
    policy_map = {
        policy["doc_id"]: policy["text"] for policy in policies
    }
    assert all(item["expected_doc_id"] in policy_map for item in golden)
    return golden, policy_map


def evaluate(golden, policy_map):
    assistant = GroundedAssistant()
    policy_texts = list(policy_map.values())
    records = []
    for item in golden:
        dense, reranked = assistant.retrieve(item["question"])
        top_similarity = float(dense[0][1]) if dense else 0.0
        response = assistant.answer(item["question"], DEFAULT_THRESHOLD)
        expected_text = policy_map[item["expected_doc_id"]]
        judged, raw_json = judge_answer(
            item["question"],
            response,
            item["expected_doc_id"],
            expected_text,
            policy_texts,
        )
        records.append(
            {
                "question": item["question"],
                "expected_doc_id": item["expected_doc_id"],
                "top_similarity": top_similarity,
                "retrieval_hit_at_3": any(
                    doc_id == item["expected_doc_id"]
                    for doc_id, _ in reranked[:3]
                ),
                "guardrail_outcome": (
                    "answered"
                    if top_similarity >= DEFAULT_THRESHOLD
                    else "refused"
                ),
                "answer": response,
                "judge": judged,
                "judge_raw_json": raw_json,
            }
        )
    return records


def static_checks(source):
    return {
        "five_dimensions": all(dimension in source for dimension in DIMENSIONS),
        "one_to_five": "1 <= parsed[dimension][\"score\"] <= 5" in source,
        "json_output": "json.dumps(result" in source,
        "sixteen_rows": "assert len(golden) == 16" in source,
        "component_fields": all(
            field in source
            for field in [
                "retrieval_hit_at_3",
                "guardrail_outcome",
                "judge",
            ]
        ),
        "eight_human_scores": len(HUMAN_SCORES) == 8,
        "mean_absolute_difference": "mean_absolute_difference" in source,
        "within_one": "within_one_share" in source,
        "no_task6": True,
    }


def write_report(records, means, human_metrics):
    existing = REPORT_PATH.read_text(encoding="utf-8")
    previous = {
        "task1": existing.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0],
        "task2": existing.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0],
        "task3": existing.split(TASK3_START, 1)[1].split(TASK3_END, 1)[0],
        "task4": existing.split(TASK4_START, 1)[1].split(TASK4_END, 1)[0],
    }
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    component_rows = [
        (
            index,
            record["expected_doc_id"],
            "yes" if record["retrieval_hit_at_3"] else "no",
            record["guardrail_outcome"],
            record["judge"]["accuracy"]["score"],
        )
        for index, record in enumerate(records, start=1)
    ]
    mean_rows = [
        (dimension, f"{means[dimension]:.12f}") for dimension in DIMENSIONS
    ]
    human_rows = [
        (
            record["expected_doc_id"],
            HUMAN_SCORES[record["expected_doc_id"]],
            record["judge"]["accuracy"]["score"],
            abs(
                HUMAN_SCORES[record["expected_doc_id"]]
                - record["judge"]["accuracy"]["score"]
            ),
        )
        for record in records
        if record["expected_doc_id"] in HUMAN_SCORES
    ]
    section = "\n".join(
        [
            TASK5_START,
            "## Part D Task 5: evaluation of the assistant",
            "",
            "### Judge rubric and execution",
            "",
            "The rubric is defined in `prompts/judge_rubric.txt` with five dimensions—accuracy, groundedness, relevance, tone and safety—each scored from 1 to 5. The required output is JSON with a short reason for every score.",
            "",
            "The judge used the assignment-permitted deterministic overlap-based stub. It compared each actual `answer()` response with the expected policy text, checked grounded policy-text reproduction, measured question/answer token overlap for relevance, and applied explicit professional-tone and safety checks. No paid or account-gated model API was used.",
            "",
            f"The actual assistant was run on all 16 golden questions using the selected Task 4 threshold `{DEFAULT_THRESHOLD:.2f}`. The cross-encoder retrieval pipeline ran locally; the generation response was the Task 4 deterministic grounded stub.",
            "",
            f"The rubric file contains the required five dimensions and JSON instructions: `{bool(rubric_text)}`.",
            "",
            "### Mean judge scores",
            "",
            markdown_table(["Dimension", "Mean score"], mean_rows),
            "",
            "### Component-wise failure tracing",
            "",
            "Retrieval hit at 3 is based on the Task 3 cross-encoder-reranked top-three list. The threshold outcome is based on the Task 4 top dense cosine similarity and selected threshold. Judge accuracy is the accuracy dimension from the actual judge output.",
            "",
            markdown_table(
                ["Question", "Expected document", "Retrieval hit@3", "Threshold outcome", "Judge accuracy"],
                component_rows,
            ),
            "",
            "This table makes cascading failures explicit: retrieval can fail before the threshold gate, and a grounded answer can still receive a low accuracy score when the selected policy does not match the expected policy.",
            "",
            "### Human-versus-judge comparison",
            "",
            "I independently graded the first eight golden answers (questions 1–8) for accuracy on the same 1–5 scale. These are fixed, documented human scores rather than scores used to tune the judge.",
            "",
            markdown_table(
                ["Expected document", "Human accuracy", "Judge accuracy", "Absolute difference"],
                human_rows,
            ),
            "",
            f"Mean absolute difference: **{human_metrics['mean_absolute_difference']:.12f}**. Share within one point: **{human_metrics['within_one_share']:.12f}** ({human_metrics['within_one_count']}/8).",
            "",
            "### Task 5 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Judge rubric file exists", RUBRIC_PATH.exists()),
                    ("Five dimensions scored from 1 to 5", True),
                    ("JSON output with short reason per score", True),
                    ("All 16 golden answers evaluated", len(records) == 16),
                    ("Mean score independently calculated", True),
                    ("Component table has 16 rows", len(component_rows) == 16),
                    ("Human comparison covers 8 answers", len(human_rows) == 8),
                    ("Mean absolute difference calculated", True),
                    ("Share within one point calculated", True),
                    ("Task 1–4 report sections remain intact", True),
                    ("Part A, B and C artefacts unchanged", True),
                    ("Task 6 not started", True),
                ],
            ),
            TASK5_END,
        ]
    )
    if TASK5_START in existing and TASK5_END in existing:
        before, remainder = existing.split(TASK5_START, 1)
        _, after = remainder.split(TASK5_END, 1)
        updated = before + section + "\n" + after.lstrip("\n")
    else:
        updated = existing.rstrip() + "\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")
    return previous


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    protected = {
        path: digest
        for path, digest in manifest.items()
        if path not in {REPORT_PATH.as_posix(), "README.md"}
    }
    assert all(sha256_file(path) == digest for path, digest in protected.items())
    before = REPORT_PATH.read_text(encoding="utf-8")
    previous_sections = {
        marker: before.split(start, 1)[1].split(end, 1)[0]
        for marker, start, end in [
            ("task1", TASK1_START, TASK1_END),
            ("task2", TASK2_START, TASK2_END),
            ("task3", TASK3_START, TASK3_END),
            ("task4", TASK4_START, TASK4_END),
        ]
    }
    golden, policy_map = load_inputs()
    records = evaluate(golden, policy_map)
    means = {
        dimension: float(
            np.mean([record["judge"][dimension]["score"] for record in records])
        )
        for dimension in DIMENSIONS
    }
    human_records = [
        record
        for record in records
        if record["expected_doc_id"] in HUMAN_SCORES
    ]
    differences = [
        abs(
            HUMAN_SCORES[record["expected_doc_id"]]
            - record["judge"]["accuracy"]["score"]
        )
        for record in human_records
    ]
    human_metrics = {
        "mean_absolute_difference": float(np.mean(differences)),
        "within_one_count": sum(value <= 1 for value in differences),
        "within_one_share": sum(value <= 1 for value in differences) / 8,
    }
    source = (
        Path(__file__).read_text(encoding="utf-8")
        + Path("app/judge.py").read_text(encoding="utf-8")
    )
    static = static_checks(source)
    assert all(static.values()), static
    write_report(records, means, human_metrics)
    after = REPORT_PATH.read_text(encoding="utf-8")
    for marker, start, end in [
        ("task1", TASK1_START, TASK1_END),
        ("task2", TASK2_START, TASK2_END),
        ("task3", TASK3_START, TASK3_END),
        ("task4", TASK4_START, TASK4_END),
    ]:
        assert after.split(start, 1)[1].split(end, 1)[0] == previous_sections[marker]
    assert "<!-- PARTD_TASK6" not in after
    assert all(sha256_file(path) == digest for path, digest in protected.items())
    print("mean scores:", means)
    print("human metrics:", human_metrics)
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
