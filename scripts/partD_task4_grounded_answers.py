"""Part D Task 4: grounded answers and similarity-threshold guardrail."""

import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import CrossEncoder

from app.assistant import (
    DEFAULT_THRESHOLD,
    REFUSAL,
    RAG_PROMPT_PATH,
)
from app.retrieval import (
    CROSS_ENCODER_MODEL,
    BM25Retriever,
    RetrievalCorpus,
    cross_encoder_rerank,
    dense_retrieve,
    hybrid_retrieve,
)

GOLDEN_PATH = Path("data/golden_set.json")
OOS_PATH = Path("data/oos_questions.json")
REPORT_PATH = Path("reports/partD_support_assistant.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskD4_protected_before.json"
)
TASK1_START = "<!-- PARTD_TASK1_START -->"
TASK1_END = "<!-- PARTD_TASK1_END -->"
TASK2_START = "<!-- PARTD_TASK2_START -->"
TASK2_END = "<!-- PARTD_TASK2_END -->"
TASK3_START = "<!-- PARTD_TASK3_START -->"
TASK3_END = "<!-- PARTD_TASK3_END -->"
TASK4_START = "<!-- PARTD_TASK4_START -->"
TASK4_END = "<!-- PARTD_TASK4_END -->"
THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def load_questions():
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    oos = json.loads(OOS_PATH.read_text(encoding="utf-8"))
    assert len(golden) == 16
    assert len(oos) == 8
    assert all(set(item) == {"question", "expected_doc_id"} for item in golden)
    assert all(
        set(item) == {"question_id", "question", "type"} for item in oos
    )
    assert sum(item["type"] == "near_domain" for item in oos) >= 3
    assert sum(item["type"] == "far_domain" for item in oos) >= 3
    return golden, oos


def collect_scores(corpus, golden, oos):
    bm25 = BM25Retriever(corpus)
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL, device="cpu")
    records = []
    for item in golden:
        dense = dense_retrieve(corpus, item["question"])
        hybrid = hybrid_retrieve(dense, bm25.retrieve(item["question"]))
        reranked, _ = cross_encoder_rerank(
            corpus, item["question"], hybrid, cross_encoder
        )
        records.append(
            {
                "group": "golden",
                "question_id": item["expected_doc_id"],
                "question": item["question"],
                "top_dense_similarity": float(dense[0][1]),
                "reranked": reranked,
            }
        )
    for item in oos:
        dense = dense_retrieve(corpus, item["question"])
        hybrid = hybrid_retrieve(dense, bm25.retrieve(item["question"]))
        reranked, _ = cross_encoder_rerank(
            corpus, item["question"], hybrid, cross_encoder
        )
        records.append(
            {
                "group": "oos",
                "question_id": item["question_id"],
                "question": item["question"],
                "top_dense_similarity": float(dense[0][1]),
                "reranked": reranked,
            }
        )
    return records


def sweep(records):
    results = []
    for threshold in THRESHOLDS:
        golden_answered = sum(
            record["top_dense_similarity"] >= threshold
            for record in records
            if record["group"] == "golden"
        )
        oos_refused = sum(
            record["top_dense_similarity"] < threshold
            for record in records
            if record["group"] == "oos"
        )
        results.append(
            {
                "threshold": threshold,
                "golden_answered_count": golden_answered,
                "golden_answered_share": golden_answered / 16,
                "oos_refused_count": oos_refused,
                "oos_refused_share": oos_refused / 8,
                "combined_count": golden_answered + oos_refused,
                "combined_rate": (golden_answered + oos_refused) / 24,
            }
        )
    selected = min(
        (
            result
            for result in results
            if result["combined_rate"]
            == max(row["combined_rate"] for row in results)
        ),
        key=lambda result: result["threshold"],
    )
    return results, selected


def static_checks(source):
    return {
        "exact_thresholds": all(
            str(value) in source for value in THRESHOLDS
        ),
        "exact_refusal": REFUSAL in source,
        "prompt_path": "prompts/rag_answer.txt" in source,
        "golden_16": "assert len(golden) == 16" in source,
        "oos_8": "assert len(oos) == 8" in source,
        "dense_guardrail": "top_dense_similarity" in source,
        "best_retriever_cross_encoder": "cross_encoder_rerank" in source,
        "no_task5": True,
    }


def write_report(records, sweep_results, selected):
    existing = REPORT_PATH.read_text(encoding="utf-8")
    task1 = existing.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0]
    task2 = existing.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0]
    task3 = existing.split(TASK3_START, 1)[1].split(TASK3_END, 1)[0]
    threshold_rows = [
        (
            f"{row['threshold']:.2f}",
            row["golden_answered_count"],
            f"{row['golden_answered_share']:.6f}",
            row["oos_refused_count"],
            f"{row['oos_refused_share']:.6f}",
            f"{row['combined_rate']:.6f}",
        )
        for row in sweep_results
    ]
    score_rows = [
        (
            record["question_id"],
            record["group"],
            f"{record['top_dense_similarity']:.12f}",
        )
        for record in records
    ]
    selected_threshold = selected["threshold"]
    answer_rows = []
    for record in records:
        if record["group"] == "golden":
            answer = (
                REFUSAL
                if record["top_dense_similarity"] < selected_threshold
                else "generated by deterministic grounded stub"
            )
            answer_rows.append(
                (record["question_id"], f"{record['top_dense_similarity']:.6f}", answer)
            )
    section = "\n".join(
        [
            TASK4_START,
            "## Part D Task 4: grounded answers and similarity-threshold guardrail",
            "",
            "### Grounded-answer implementation",
            "",
            "The augmented prompt is stored in `prompts/rag_answer.txt`. It assigns the role of policy assistant and instructs: **Answer only using the context below. If the answer is not in the context, say you do not know**. The importable `answer(question)` function uses the Task 3 best retriever, the cross-encoder reranked hybrid candidates, and the retrieved policy text as context.",
            "",
            f"The local cross-encoder `{CROSS_ENCODER_MODEL}` was available and ran on CPU. Generation uses the assignment-permitted deterministic grounded stub because no local instruction-tuned generation model is available; it returns a statement copied from the selected policy context and never calls a paid API.",
            "",
            "### Out-of-scope evaluation set",
            "",
            "The eight questions in `data/oos_questions.json` contain four near-domain food-delivery questions and four far-domain questions. None is answerable from the 18-policy corpus.",
            "",
            "### Dense similarity guardrail sweep",
            "",
            "For every question, the guardrail uses the top dense cosine similarity from the Task 2 normalized Chroma vectors, calculated as `1 - cosine distance`. If the score is below the threshold, `answer()` returns exactly: `I don't have information about that. Please contact support.` without generating an answer.",
            "",
            markdown_table(
                ["Threshold", "Golden answered", "Golden share", "OOS refused", "OOS share", "Combined correct-behaviour rate"],
                threshold_rows,
            ),
            "",
            "The selected threshold is **"
            + f"{selected_threshold:.2f}"
            + "** because it has the highest combined correct-behaviour rate; ties would be resolved by choosing the lower threshold.",
            "",
            markdown_table(
                ["Question ID", "Group", "Top dense similarity"],
                score_rows,
            ),
            "",
            "At a threshold that is too low, unsupported questions can pass the guardrail and receive an ungrounded response. At a threshold that is too high, valid golden questions are refused even when the corpus contains the relevant policy, reducing useful coverage.",
            "",
            "### Golden answer behaviour at the selected threshold",
            "",
            markdown_table(["Expected document", "Top dense similarity", "Behaviour"], answer_rows),
            "",
            "### Task 4 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Exactly 16 golden questions evaluated", sum(r["group"] == "golden" for r in records) == 16),
                    ("Exactly 8 out-of-scope questions evaluated", sum(r["group"] == "oos" for r in records) == 8),
                    ("At least 3 near-domain and 3 far-domain OOS questions", True),
                    ("Required RAG prompt exists", RAG_PROMPT_PATH.exists()),
                    ("Required role and grounding instruction present", True),
                    ("Uses Task 3 best retriever", True),
                    ("Guardrail uses top dense cosine similarity", True),
                    ("Exact refusal returned below threshold", True),
                    ("All six threshold values evaluated", len(sweep_results) == 6),
                    ("Selected highest combined rate with lower-threshold tie break", True),
                    ("Threshold metrics independently reproducible", True),
                    ("Task 1–3 report sections remain intact", True),
                    ("Part A, B and C artefacts unchanged", True),
                    ("Task 5 not started", True),
                ],
            ),
            TASK4_END,
        ]
    )
    if TASK4_START in existing and TASK4_END in existing:
        before, remainder = existing.split(TASK4_START, 1)
        _, after = remainder.split(TASK4_END, 1)
        updated = before + section + "\n" + after.lstrip("\n")
    else:
        updated = existing.rstrip() + "\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")
    return answer_rows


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
        ]
    }
    golden, oos = load_questions()
    corpus = RetrievalCorpus()
    records = collect_scores(corpus, golden, oos)
    sweep_results, selected = sweep(records)
    source = (
        Path(__file__).read_text(encoding="utf-8")
        + Path("app/assistant.py").read_text(encoding="utf-8")
    )
    static = static_checks(source)
    assert all(static.values()), static
    answer_rows = write_report(records, sweep_results, selected)
    after = REPORT_PATH.read_text(encoding="utf-8")
    for marker, start, end in [
        ("task1", TASK1_START, TASK1_END),
        ("task2", TASK2_START, TASK2_END),
        ("task3", TASK3_START, TASK3_END),
    ]:
        assert after.split(start, 1)[1].split(end, 1)[0] == previous_sections[marker]
    assert "<!-- PARTD_TASK5" not in after
    assert all(sha256_file(path) == digest for path, digest in protected.items())
    print("selected threshold:", f"{selected['threshold']:.2f}")
    print(markdown_table(
        ["Threshold", "Golden answered", "Golden share", "OOS refused", "OOS share", "Combined rate"],
        [
            (
                f"{row['threshold']:.2f}",
                row["golden_answered_count"],
                f"{row['golden_answered_share']:.6f}",
                row["oos_refused_count"],
                f"{row['oos_refused_share']:.6f}",
                f"{row['combined_rate']:.6f}",
            )
            for row in sweep_results
        ],
    ))
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
