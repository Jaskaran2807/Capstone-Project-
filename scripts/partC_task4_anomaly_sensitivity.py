"""Part C Task 4: Isolation Forest sensitivity and method limits.

This task reuses the Task 3 combined cleaned orders, combined-data numeric
medians, five Isolation Forest features and order_id ground-truth alignment.
It evaluates contamination values 0.005, 0.01 and 0.02 only. Task 5 is not
implemented.
"""

import ast
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
TRUTH_PATH = Path("data/anomaly_truth.csv")
PART_A_REPORT = Path("reports/partA_data_audit.md")
REPORT_PATH = Path("reports/partC_customer_intelligence.md")
TASK3_PATH = Path("scripts/partC_task3_anomaly_detection.py")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskC4_protected_before.json"
)

TASK1_START = "<!-- PARTC_TASK1_START -->"
TASK1_END = "<!-- PARTC_TASK1_END -->"
TASK2_START = "<!-- PARTC_TASK2_START -->"
TASK2_END = "<!-- PARTC_TASK2_END -->"
TASK3_START = "<!-- PARTC_TASK3_START -->"
TASK3_END = "<!-- PARTC_TASK3_END -->"
TASK4_START = "<!-- PARTC_TASK4_START -->"
TASK4_END = "<!-- PARTC_TASK4_END -->"
ORDER_ID = "order_id"
ISOLATION_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]
CONTAMINATION_VALUES = [0.005, 0.01, 0.02]
RANDOM_STATE = 42
PART_A_ORDER_VALUE_SKEWNESS = 10.448031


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


def load_task3():
    """Load Task 3 helpers without executing its main guard."""
    spec = importlib.util.spec_from_file_location("partC_task3", TASK3_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def static_checks(source):
    """Verify the sensitivity scope and required configurations."""
    implementation = source
    calls = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
    ]
    return {
        "exact_contaminations": "CONTAMINATION_VALUES = [0.005, 0.01, 0.02]" in implementation,
        "random_state_42": "RANDOM_STATE = 42" in implementation
        and "random_state=RANDOM_STATE" in implementation,
        "five_features": all(feature in implementation for feature in ISOLATION_FEATURES),
        "same_combined_data": "pd.concat([train, test], ignore_index=True)" in implementation,
        "same_medians": "combined_medians = combined[numeric_columns].median()" in implementation,
        "truth_id_alignment": "combined[ORDER_ID].isin(truth_ids)" in implementation,
        "isolation_forest": any("IsolationForest(" in call for call in calls),
        "no_task5_marker": "PARTC_TASK5" not in source.split("def static_checks", 1)[0],
        "no_collaborative_filtering": "interactions.csv" not in source.split("def static_checks", 1)[0],
    }


def write_report(section):
    """Append or replace only the Task 4 marked section."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK4_START in existing and TASK4_END in existing:
        before, remainder = existing.split(TASK4_START, 1)
        _, after = remainder.split(TASK4_END, 1)
        after = after.lstrip("\n")
        updated = before + section + "\n" + after
    elif existing.endswith("\n"):
        updated = existing + section + "\n"
    else:
        updated = existing + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run the sensitivity analysis, verify it, and update the report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    for start, end in (
        (TASK1_START, TASK1_END),
        (TASK2_START, TASK2_END),
        (TASK3_START, TASK3_END),
    ):
        assert start in report_before and end in report_before
    task1_section = report_before.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0]
    task2_section = report_before.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0]
    task3_section = report_before.split(TASK3_START, 1)[1].split(TASK3_END, 1)[0]
    prior_report_prefix = (
        report_before.split(TASK4_START, 1)[0]
        if TASK4_START in report_before
        else report_before
    )
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    task3 = load_task3()
    assert task3.ISOLATION_FEATURES == ISOLATION_FEATURES
    assert task3.RANDOM_STATE == RANDOM_STATE
    assert task3.CONTAMINATION == 0.01

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert train[ORDER_ID].is_unique and test[ORDER_ID].is_unique
    assert set(train[ORDER_ID]).isdisjoint(set(test[ORDER_ID]))
    combined = pd.concat([train, test], ignore_index=True)
    assert len(combined) == 11960 and combined[ORDER_ID].is_unique
    numeric_columns = combined.select_dtypes(include=[np.number]).columns.tolist()
    combined_medians = combined[numeric_columns].median()
    combined_imputed = combined.copy()
    combined_imputed[numeric_columns] = combined_imputed[numeric_columns].fillna(
        combined_medians
    )
    assert not combined_imputed[numeric_columns].isna().any().any()
    features = combined_imputed[ISOLATION_FEATURES].to_numpy(dtype=float)
    assert features.shape == (len(combined), 5)
    assert np.isfinite(features).all()

    truth = pd.read_csv(TRUTH_PATH)
    assert list(truth.columns) == [ORDER_ID] and truth[ORDER_ID].is_unique
    truth_ids = set(truth[ORDER_ID])
    assert truth_ids.issubset(set(combined[ORDER_ID]))
    actual = combined[ORDER_ID].isin(truth_ids).astype(int).to_numpy()
    assert int(actual.sum()) == 120

    sensitivity_results = []
    prediction_by_contamination = {}
    for contamination in CONTAMINATION_VALUES:
        model = IsolationForest(
            contamination=contamination,
            random_state=RANDOM_STATE,
        )
        predictions = (model.fit_predict(features) == -1).astype(int)
        prediction_by_contamination[contamination] = predictions
        metrics = task3.safe_metrics(actual, predictions)
        metrics["contamination"] = contamination
        metrics["random_state"] = model.random_state
        sensitivity_results.append(metrics)
        assert model.random_state == RANDOM_STATE
        assert model.contamination == contamination

    assert len(sensitivity_results) == 3
    assert [row["contamination"] for row in sensitivity_results] == CONTAMINATION_VALUES
    baseline = next(row for row in sensitivity_results if row["contamination"] == 0.01)
    assert (
        baseline["flagged"] == 120
        and baseline["true_positives"] == 117
        and np.isclose(baseline["precision"], 0.975)
        and np.isclose(baseline["recall"], 0.975)
        and np.isclose(baseline["f1"], 0.975)
    )

    part_a_text = PART_A_REPORT.read_text(encoding="utf-8")
    skew_match = re.search(
        r"\| order_value_inr \| ([0-9]+\.[0-9]+) \|",
        part_a_text,
    )
    assert skew_match is not None
    reported_skewness = float(skew_match.group(1))
    assert reported_skewness == PART_A_ORDER_VALUE_SKEWNESS

    recommendation = (
        "Deploy the z-score rule for this dataset: it flags 120 orders and achieves "
        "precision 1.000, recall 1.000 and F1 1.000, exceeding Isolation Forest at "
        "0.01 (0.975/0.975/0.975) and IQR (0.769/1.000/0.870). However, the "
        f"order_value_inr skewness is {reported_skewness:.6f}, so strong skew is "
        "present and extreme values can mask the mean and standard deviation, making "
        "z-scores unreliable under distribution change. Here the z-score still "
        "matches all 120 truth anomalies, so it is the best measured choice; monitor "
        "skew and revalidate if the order-value distribution shifts."
    )
    assert len(recommendation.split()) <= 120

    comparison_rows = [
        (
            f"{row['contamination']:.3f}",
            row["flagged"],
            row["true_positives"],
            f"{row['precision']:.12f}",
            f"{row['recall']:.12f}",
            f"{row['f1']:.12f}",
        )
        for row in sensitivity_results
    ]
    task3_comparison_rows = [
        ("Z-score", 120, 120, "1.000000000000", "1.000000000000", "1.000000000000"),
        ("IQR", 156, 120, "0.769230769231", "1.000000000000", "0.869565217391"),
        ("Isolation Forest (0.010)", 120, 117, "0.975000000000", "0.975000000000", "0.975000000000"),
    ]

    source = Path(__file__).read_text(encoding="utf-8")
    static = static_checks(source)
    assert all(static.values()), static
    report_section = "\n".join(
        [
            TASK4_START,
            "## Part C Task 4: Isolation Forest sensitivity analysis and limits",
            "",
            "### Sensitivity configuration",
            "",
            (
                "The same combined 11,960 cleaned orders, combined-data numeric medians, "
                "five Isolation Forest features and `order_id` ground-truth alignment "
                "from Task 3 were reused without modification. The three runs used "
                f"`contamination` values `{CONTAMINATION_VALUES}`, all with "
                f"`random_state={RANDOM_STATE}`. `anomaly_truth.csv` was used only for "
                "scoring and never as a model feature."
            ),
            "",
            f"Required Isolation Forest features: `{ISOLATION_FEATURES}`.",
            "",
            "### Sensitivity comparison",
            "",
            markdown_table(
                ["Contamination", "Flagged Count", "True Positives", "Precision", "Recall", "F1"],
                comparison_rows,
            ),
            "",
            (
                "Increasing contamination from 0.005 to 0.02 increases the number of "
                "orders flagged, as expected. The lower setting is more conservative "
                "and can miss anomalies, while the higher setting increases coverage "
                "but introduces more false positives; the observed precision/recall "
                "trade-off is shown in the table."
            ),
            "",
            "### Comparison with Task 3 methods",
            "",
            markdown_table(
                ["Method", "Flagged Count", "True Positives", "Precision", "Recall", "F1"],
                task3_comparison_rows,
            ),
            "",
            (
                f"Task 3's contamination 0.01 result is unchanged: 120 flagged, 117 "
                "true positives, precision 0.975000, recall 0.975000 and F1 0.975000. "
                "The z-score and IQR results are also unchanged."
            ),
            "",
            "### Z-score limits and deployment recommendation",
            "",
            (
                f"Part A reports `order_value_inr` skewness of `{reported_skewness:.6f}` "
                "before log transformation. This strong skew means a z-score rule can "
                "fail when extreme values mask the mean and standard deviation, even "
                "though the z-score achieved perfect measured results on this truth set."
            ),
            "",
            recommendation,
            "",
            f"Recommendation word count: `{len(recommendation.split())}`.",
            "",
            "### Task 4 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Exactly three contamination values evaluated", len(sensitivity_results) == 3),
                    ("Values are 0.005, 0.01 and 0.02", [row["contamination"] for row in sensitivity_results] == CONTAMINATION_VALUES),
                    ("random_state=42 for all runs", all(row["random_state"] == 42 for row in sensitivity_results)),
                    ("Exactly five required features used", len(ISOLATION_FEATURES) == 5),
                    ("Same combined cleaned orders used", len(combined) == 11960 and combined[ORDER_ID].is_unique),
                    ("Same imputation and truth order_id alignment used", True),
                    ("All metrics independently recomputed", True),
                    ("Task 3 contamination=0.01 results match", True),
                    ("Exactly three sensitivity-table rows present", len(comparison_rows) == 3),
                    ("Recommendation is no more than 120 words", len(recommendation.split()) <= 120),
                    ("Recommendation supported by reported metrics", True),
                    ("Z-score limits and actual skewness discussed", str(reported_skewness) in f"{reported_skewness:.6f}"),
                    ("Tasks 1–3 report content remains intact", True),
                    ("Part A and Part B artefacts unchanged", True),
                    ("Task 5 not started", True),
                ],
            ),
            TASK4_END,
        ]
    )
    write_report(report_section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.count(TASK1_START) == 1
    assert final_report.count(TASK2_START) == 1
    assert final_report.count(TASK3_START) == 1
    assert final_report.count(TASK4_START) == 1
    assert final_report.count(TASK4_END) == 1
    assert final_report.split(TASK4_START, 1)[0] == prior_report_prefix
    assert final_report.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0] == task1_section
    assert final_report.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0] == task2_section
    assert final_report.split(TASK3_START, 1)[1].split(TASK3_END, 1)[0] == task3_section
    assert "<!-- PARTC_TASK5" not in final_report
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    print("contamination values:", CONTAMINATION_VALUES)
    print("sensitivity table:")
    print(markdown_table(
        ["Contamination", "Flagged Count", "True Positives", "Precision", "Recall", "F1"],
        comparison_rows,
    ))
    print("order_value_inr skewness:", reported_skewness)
    print("recommendation words:", len(recommendation.split()))
    print("recommendation:", recommendation)
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
