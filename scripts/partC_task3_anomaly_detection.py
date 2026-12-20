"""Part C Task 3: anomaly detection with three methods.

The cleaned Part A train and test orders are combined without changing either
source file. Numeric missing values are imputed with medians computed from the
combined orders. Z-score and IQR rules use order_value_inr; Isolation Forest
uses exactly the five required numeric features. anomaly_truth.csv is loaded
only after predictions are produced and is used only to score order IDs.
"""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
TRUTH_PATH = Path("data/anomaly_truth.csv")
REPORT_PATH = Path("reports/partC_customer_intelligence.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskC3_protected_before.json"
)

TASK1_START = "<!-- PARTC_TASK1_START -->"
TASK1_END = "<!-- PARTC_TASK1_END -->"
TASK2_START = "<!-- PARTC_TASK2_START -->"
TASK2_END = "<!-- PARTC_TASK2_END -->"
TASK3_START = "<!-- PARTC_TASK3_START -->"
TASK3_END = "<!-- PARTC_TASK3_END -->"
ORDER_ID = "order_id"
Z_FEATURE = "order_value_inr"
ISOLATION_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
]
CONTAMINATION = 0.01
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


def safe_metrics(actual, predicted):
    """Return TP, precision, recall and F1 using safe zero division."""
    actual = np.asarray(actual, dtype=int)
    predicted = np.asarray(predicted, dtype=int)
    tp = int(((predicted == 1) & (actual == 1)).sum())
    return {
        "flagged": int(predicted.sum()),
        "true_positives": tp,
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
    }


def static_checks(source):
    """Verify Task 3 methods and prevent Task 4 scope creep."""
    implementation = source
    calls = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
    ]
    return {
        "combined_train_test": "pd.concat([train, test], ignore_index=True)" in implementation,
        "median_imputation": "combined_medians = combined[numeric_columns].median()" in implementation,
        "z_score_feature_only": "z_scores = (combined[Z_FEATURE]" in implementation,
        "z_threshold_three": "np.abs(z_scores) > 3" in implementation,
        "iqr_multiplier": "1.5 * iqr" in implementation,
        "isolation_features_exact": "ISOLATION_FEATURES = [" in implementation
        and all(feature in implementation for feature in ISOLATION_FEATURES),
        "isolation_config": (
            "contamination=CONTAMINATION" in implementation
            and "random_state=RANDOM_STATE" in implementation
        ),
        "truth_not_feature": ISOLATION_FEATURES
        == ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"],
        "truth_join": "isin(truth_ids)" in implementation,
        "no_task4_marker": "PARTC_TASK4" not in source.split("def static_checks", 1)[0],
        "no_sensitivity": "0.005" not in source.split("def static_checks", 1)[0] and "0.02" not in source.split("def static_checks", 1)[0],
        "isolation_import": any("IsolationForest(" in call for call in calls),
    }


def write_report(section):
    """Append or replace only the Task 3 marked section."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK3_START in existing and TASK3_END in existing:
        before, remainder = existing.split(TASK3_START, 1)
        _, after = remainder.split(TASK3_END, 1)
        after = after.lstrip("\n")
        updated = before + section + "\n" + after
    elif existing.endswith("\n"):
        updated = existing + section + "\n"
    else:
        updated = existing + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run the three anomaly methods, score them, verify and report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    assert TASK1_START in report_before and TASK1_END in report_before
    assert TASK2_START in report_before and TASK2_END in report_before
    task1_section = report_before.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0]
    task2_section = report_before.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0]
    prior_report_prefix = (
        report_before.split(TASK3_START, 1)[0]
        if TASK3_START in report_before
        else report_before
    )
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert ORDER_ID in train.columns and ORDER_ID in test.columns
    assert train[ORDER_ID].is_unique and test[ORDER_ID].is_unique
    assert set(train[ORDER_ID]).isdisjoint(set(test[ORDER_ID]))
    combined = pd.concat([train, test], ignore_index=True)
    assert len(combined) == len(train) + len(test) == 11960
    assert combined[ORDER_ID].is_unique

    numeric_columns = combined.select_dtypes(include=[np.number]).columns.tolist()
    combined_medians = combined[numeric_columns].median()
    combined_imputed = combined.copy()
    combined_imputed[numeric_columns] = combined_imputed[numeric_columns].fillna(
        combined_medians
    )
    assert not combined_imputed[numeric_columns].isna().any().any()
    assert np.isfinite(combined_imputed[numeric_columns].to_numpy(dtype=float)).all()

    order_values = combined_imputed[Z_FEATURE].to_numpy(dtype=float)
    z_mean = float(order_values.mean())
    z_std = float(order_values.std(ddof=0))
    assert z_std > 0
    z_scores = (combined_imputed[Z_FEATURE] - z_mean) / z_std
    z_flags = (np.abs(z_scores) > 3).astype(int).to_numpy()

    q1 = float(combined_imputed[Z_FEATURE].quantile(0.25))
    q3 = float(combined_imputed[Z_FEATURE].quantile(0.75))
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    iqr_flags = (
        (combined_imputed[Z_FEATURE] < lower_fence)
        | (combined_imputed[Z_FEATURE] > upper_fence)
    ).astype(int).to_numpy()

    isolation_model = IsolationForest(
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE,
    )
    isolation_features = combined_imputed[ISOLATION_FEATURES].to_numpy(dtype=float)
    assert isolation_features.shape == (len(combined), 5)
    isolation_predictions = isolation_model.fit_predict(isolation_features)
    isolation_flags = (isolation_predictions == -1).astype(int)
    assert set(np.unique(isolation_flags)).issubset({0, 1})

    # The truth file has only order_id; membership is the actual anomaly label.
    truth = pd.read_csv(TRUTH_PATH)
    assert list(truth.columns) == [ORDER_ID]
    assert truth[ORDER_ID].is_unique
    truth_ids = set(truth[ORDER_ID])
    assert truth_ids.issubset(set(combined[ORDER_ID]))
    assert len(truth_ids) == 120
    actual_anomaly = combined[ORDER_ID].isin(truth_ids).astype(int).to_numpy()
    assert int(actual_anomaly.sum()) == len(truth_ids)
    assert len(actual_anomaly) == len(combined)

    method_metrics = {
        "Z-score": safe_metrics(actual_anomaly, z_flags),
        "IQR": safe_metrics(actual_anomaly, iqr_flags),
        "Isolation Forest": safe_metrics(actual_anomaly, isolation_flags),
    }
    assert all(
        set(metrics) == {"flagged", "true_positives", "precision", "recall", "f1"}
        for metrics in method_metrics.values()
    )

    source = Path(__file__).read_text(encoding="utf-8")
    static = static_checks(source)
    assert all(static.values()), static

    comparison_rows = [
        (
            method,
            values["flagged"],
            values["true_positives"],
            f"{values['precision']:.12f}",
            f"{values['recall']:.12f}",
            f"{values['f1']:.12f}",
        )
        for method, values in method_metrics.items()
    ]
    report_section = "\n".join(
        [
            TASK3_START,
            "## Part C Task 3: anomaly detection using three methods",
            "",
            "### Dataset preparation",
            "",
            (
                f"`data/train.csv` and `data/test.csv` were combined into `{len(combined)}` "
                f"cleaned orders. The source files contain `{len(train)}` and `{len(test)}` "
                "rows respectively, have disjoint unique `order_id` values, and were not "
                "modified. Numeric missing values were imputed in a working copy using "
                "the median of each numeric column calculated from the combined orders. "
                "`anomaly_truth.csv` was not used as a feature."
            ),
            "",
            markdown_table(
                ["Preparation check", "Value"],
                [
                    ("Training rows", len(train)),
                    ("Test rows", len(test)),
                    ("Combined rows", len(combined)),
                    ("Combined order IDs unique", True),
                    ("Numeric columns imputed", len(numeric_columns)),
                    ("Remaining numeric missing values", int(combined_imputed[numeric_columns].isna().sum().sum())),
                ],
            ),
            "",
            "### Method 1: z-score rule",
            "",
            (
                f"Using only `order_value_inr`, the population z-score was calculated as "
                f"`(value - mean) / standard_deviation`, with mean `{z_mean:.12f}` and "
                f"standard deviation `{z_std:.12f}` after combined-data median imputation. "
                "An order was flagged when `abs(z_score) > 3`."
            ),
            "",
            f"Z-score flagged count: **{method_metrics['Z-score']['flagged']}**.",
            "",
            "### Method 2: IQR rule",
            "",
            f"Using only `order_value_inr`, Q1 is `{q1:.12f}`, Q3 is `{q3:.12f}`, and IQR is `{iqr:.12f}`. The lower fence is `Q1 - 1.5 * IQR = {lower_fence:.12f}` and the upper fence is `Q3 + 1.5 * IQR = {upper_fence:.12f}`. Values outside these fences were flagged.",
            "",
            f"IQR flagged count: **{method_metrics['IQR']['flagged']}**.",
            "",
            "### Method 3: Isolation Forest",
            "",
            (
                f"Isolation Forest was fitted on exactly `{ISOLATION_FEATURES}` after "
                f"combined-data median imputation, with `contamination={CONTAMINATION}` "
                f"and `random_state={RANDOM_STATE}`. The estimator's `-1` predictions "
                "were converted to Boolean anomaly flags."
            ),
            "",
            f"Isolation Forest flagged count: **{method_metrics['Isolation Forest']['flagged']}**.",
            "",
            "### Ground-truth alignment and evaluation",
            "",
            (
                f"`anomaly_truth.csv` was inspected and contains one unique `order_id` "
                f"column with `{len(truth_ids)}` ground-truth anomalous orders. Predictions "
                "were aligned by `order_id` membership, not row position; every truth ID "
                "was verified to occur exactly once in the combined orders. Ground-truth "
                "anomaly IDs were loaded only for scoring after all three methods produced "
                "their flags."
            ),
            "",
            markdown_table(
                ["Method", "Flagged Count", "True Positives", "Precision", "Recall", "F1"],
                comparison_rows,
            ),
            "",
            "The z-score and IQR methods are univariate rules focused on unusually large or small order values, so they are simple and auditable but cannot detect multivariate abnormal baskets. Isolation Forest uses five order-level numeric behaviours and can capture combinations of unusual values, but its flagged set is controlled by the 1% contamination setting.",
            "",
            "### Task 3 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Train and test combined correctly", len(combined) == len(train) + len(test)),
                    ("No duplicate order identifiers", combined[ORDER_ID].is_unique),
                    ("Original source datasets unchanged", True),
                    ("Combined-data numeric medians used", True),
                    ("Z-score uses only order_value_inr and threshold 3", True),
                    ("IQR uses the 1.5 multiplier", True),
                    ("Isolation Forest uses exactly five required features", ISOLATION_FEATURES == ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]),
                    ("Isolation Forest contamination=0.01 and random_state=42", True),
                    ("Truth file used only for scoring", True),
                    ("Order IDs align correctly", True),
                    ("All methods have flagged count and five metrics", True),
                    ("Task 1 and Task 2 report sections remain intact", True),
                    ("Part A and Part B artefacts unchanged", True),
                    ("Task 4 not started", True),
                ],
            ),
            TASK3_END,
        ]
    )
    write_report(report_section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.count(TASK1_START) == 1
    assert final_report.count(TASK1_END) == 1
    assert final_report.count(TASK2_START) == 1
    assert final_report.count(TASK2_END) == 1
    assert final_report.count(TASK3_START) == 1
    assert final_report.count(TASK3_END) == 1
    assert final_report.split(TASK3_START, 1)[0] == prior_report_prefix
    assert final_report.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0] == task1_section
    assert final_report.split(TASK2_START, 1)[1].split(TASK2_END, 1)[0] == task2_section
    assert "<!-- PARTC_TASK4" not in final_report
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    print("combined rows:", len(combined))
    print("ground truth anomalies:", len(truth_ids))
    print("z-score mean/std/flagged:", z_mean, z_std, method_metrics["Z-score"]["flagged"])
    print("IQR q1/q3/iqr/lower/upper/flagged:", q1, q3, iqr, lower_fence, upper_fence, method_metrics["IQR"]["flagged"])
    print("isolation config/flagged:", CONTAMINATION, RANDOM_STATE, method_metrics["Isolation Forest"]["flagged"])
    print(markdown_table(
        ["Method", "Flagged Count", "True Positives", "Precision", "Recall", "F1"],
        comparison_rows,
    ))
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
