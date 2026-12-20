"""Part B Stage 2 Task 9: framing and imbalance diagnostics.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_framing.py

This task only frames the cancellation problem and reports class-balance
diagnostics. It fits one never-cancelled DummyClassifier on training labels and
uses test labels only for reporting. No feature selection, tuning, threshold
choice or model selection is performed.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics._classification import accuracy_score

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
ETA_REPORT_PATH = Path("reports/partB_eta_model.md")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
ARTIFACT_PATH = Path("models/eta_pipeline.joblib")
FEATURES_SOURCE_PATH = Path("src/features.py")

START_MARKER = "<!-- STAGE2_TASK9_START -->"
END_MARKER = "<!-- STAGE2_TASK9_END -->"

POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
EXPECTED_LABELS = {NEGATIVE_LABEL, POSITIVE_LABEL}
TOLERANCE = 1e-9

EXPECTED_STAGE1_ARTIFACT_HASH = (
    "a93ff113387962a63ecf16f16dd23924a568de8608f317afe768128666188cc1"
)

PROTECTED_FILES = [
    "data/generate_data.py",
    "data/orders.csv",
    "data/restaurants.csv",
    "data/customers.csv",
    "data/anomaly_truth.csv",
    "data/interactions.csv",
    "data/tickets.csv",
    "data/help_center.json",
    "data/golden_set.json",
    "data/train.csv",
    "data/test.csv",
    "data/train_imputed.csv",
    "data/test_imputed.csv",
    "src/cleaning.py",
    "src/features.py",
    "scripts/partA_clean_and_audit.py",
    "scripts/partA_merge_and_groupby.py",
    "scripts/partA_numpy_exercise.py",
    "scripts/partA_eda.py",
    "scripts/partA_hypothesis_tests.py",
    "scripts/partB_stage1_baseline.py",
    "scripts/partB_stage1_features.py",
    "scripts/partB_stage1_linear_knn.py",
    "scripts/partB_stage1_regularisation.py",
    "scripts/partB_stage1_tree_ensembles.py",
    "scripts/partB_stage1_tuning.py",
    "scripts/partB_stage1_residual_segments.py",
    "scripts/partB_stage1_artefact.py",
    "reports/partA_data_audit.md",
    "reports/partA_delivery_by_city_weather.csv",
    "reports/partA_late_orders_by_city.csv",
    "reports/partB_eta_model.md",
    "experiments/experiment_log.csv",
    "models/eta_pipeline.joblib",
    ".gitignore",
    "requirements.txt",
]


def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def check_binary_encoding(df, dataset_name):
    """Assert the cancellation column has only the expected binary labels."""
    labels = df["cancelled"]
    assert not labels.isna().any(), f"{dataset_name}: missing cancelled labels."
    observed = set(pd.unique(labels))
    assert observed == EXPECTED_LABELS, (
        f"{dataset_name}: expected labels {EXPECTED_LABELS}, got {observed}."
    )
    return observed


def class_summary(df, dataset_name, label):
    """Compute training/test class counts and percentages as reporting data."""
    observed = check_binary_encoding(df, dataset_name)
    counts = df["cancelled"].value_counts()
    positive = int(counts.get(POSITIVE_LABEL, 0))
    negative = int(counts.get(NEGATIVE_LABEL, 0))
    total = len(df)
    assert positive + negative == total
    positive_pct = 100.0 * positive / total
    negative_pct = 100.0 * negative / total
    assert abs(positive_pct + negative_pct - 100.0) <= TOLERANCE
    return {
        "name": dataset_name,
        "label": label,
        "observed_labels": observed,
        "total": total,
        "positive": positive,
        "negative": negative,
        "positive_pct": positive_pct,
        "negative_pct": negative_pct,
    }


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def ast_safety_checks(source):
    """Check statically that test data is never used for fitting or search."""
    tree = ast.parse(source)
    called_names = set()
    fit_argument_text = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            called_names.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            called_names.add(node.func.attr)
            if node.func.attr in {"fit", "fit_transform"}:
                fit_argument_text.extend(ast.unparse(arg) for arg in node.args)

    forbidden = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "GridSearchCV",
        "RandomizedSearchCV",
        "train_test_split",
        "StratifiedKFold",
        "KFold",
        "SelectKBest",
        "RFE",
    }
    found_forbidden = sorted(forbidden & called_names)
    test_in_fit = any("test" in text.lower() for text in fit_argument_text)
    return {
        "findings": found_forbidden,
        "test_in_fit": test_in_fit,
        "fit_args": fit_argument_text,
        "passed": not found_forbidden and not test_in_fit,
    }


def verify_prior_work(eta_report_before, protected_hashes_before):
    """Verify Stage 1 evidence and inspect the existing leakage register."""
    assert ARTIFACT_PATH.exists(), "Stage 1 artefact is missing."
    artifact_size = ARTIFACT_PATH.stat().st_size
    artifact_hash = sha256_file(ARTIFACT_PATH)
    assert artifact_size == 3658
    assert artifact_hash == EXPECTED_STAGE1_ARTIFACT_HASH
    assert artifact_hash in eta_report_before
    assert "| File size | 0.0034885406494140625 MB (3658 bytes) |" in eta_report_before

    assert "### Complete leakage register for orders.csv" in eta_report_before
    assert "| prep_time_min | Excluded | Not reliably known |" in eta_report_before
    assert "| rider_load | Excluded | Not reliably known |" in eta_report_before
    assert "| cancelled | Excluded | Not known |" in eta_report_before
    assert "| refund_issued | Excluded | Not known |" in eta_report_before
    assert 'drop="first"' in eta_report_before

    features_source = FEATURES_SOURCE_PATH.read_text(encoding="utf-8")
    for column in (
        "prep_time_min",
        "rider_load",
        "delivery_time_min",
        "cancelled",
        "refund_issued",
    ):
        assert f'"{column}"' in features_source
    assert "make_feature_pipeline" in features_source

    current_hashes = {path: sha256_file(path) for path in PROTECTED_FILES}
    unchanged = current_hashes == protected_hashes_before
    return {
        "artifact_size": artifact_size,
        "artifact_hash": artifact_hash,
        "unchanged": unchanged,
        "changed_files": [
            path
            for path in PROTECTED_FILES
            if current_hashes[path] != protected_hashes_before[path]
        ],
    }


def build_report_section(
    train_summary,
    test_summary,
    majority_class,
    dummy_train_accuracy,
    dummy_test_accuracy,
    no_skill_pr_auc,
    artifact_size,
    artifact_hash,
    verification,
):
    """Build the Stage 2 Task 9 report section."""
    train_table = markdown_table(
        [
            "Dataset",
            "Total orders",
            "Cancelled (positive, 1)",
            "Not cancelled (negative, 0)",
            "Positive percent",
            "Negative percent",
        ],
        [
            (
                train_summary["label"],
                train_summary["total"],
                train_summary["positive"],
                train_summary["negative"],
                f"{train_summary['positive_pct']:.6f}%",
                f"{train_summary['negative_pct']:.6f}%",
            )
        ],
    )
    test_table = markdown_table(
        [
            "Dataset",
            "Total orders",
            "Cancelled (positive, 1)",
            "Not cancelled (negative, 0)",
            "Positive percent",
            "Negative percent",
        ],
        [
            (
                test_summary["label"],
                test_summary["total"],
                test_summary["positive"],
                test_summary["negative"],
                f"{test_summary['positive_pct']:.6f}%",
                f"{test_summary['negative_pct']:.6f}%",
            )
        ],
    )
    dummy_table = markdown_table(
        ["Classifier", "Dataset", "Accuracy", "Use"],
        [
            (
                "DummyClassifier(strategy='most_frequent')",
                "Training set",
                f"{dummy_train_accuracy:.6f} ({100 * dummy_train_accuracy:.6f}%)",
                "Fit on training labels only",
            ),
            (
                "DummyClassifier(strategy='most_frequent')",
                "Test set",
                f"{dummy_test_accuracy:.6f} ({100 * dummy_test_accuracy:.6f}%)",
                "Reporting only; not used for any decision",
            ),
        ],
    )
    baseline_table = markdown_table(
        ["Quantity", "Value", "Source"],
        [
            (
                "No-skill PR-AUC reference",
                f"{no_skill_pr_auc:.6f}",
                f"Training positive rate = {train_summary['positive']} / {train_summary['total']}",
            )
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )

    metric_sentences = [
        "Accuracy is a poor headline metric because the never-cancelled dummy already achieves high accuracy while finding no cancellations, and ROC-AUC can look favourable because it averages over many thresholds dominated by the abundant negative class.",
        "Precision-recall AUC is preferred because it summarises precision and recall across thresholds for the rare cancelled class, exposing missed cancellations and false alarms that headline accuracy hides.",
    ]
    assert len(metric_sentences) == 2
    assert all(sentence.endswith(".") for sentence in metric_sentences)

    return "\n".join(
        [
            START_MARKER,
            "## Stage 2 Task 9: framing and imbalance diagnostics",
            "",
            "### Problem framing",
            "",
            "The model will predict whether an order will be cancelled, using only information available at order time. The verified encoding in both Part A files is `cancelled=0` for a completed order and `cancelled=1` for a cancelled order, so `1` is the positive class and `0` is the negative class. The business purpose is to proactively identify risky orders so operations can confirm them before a rider is wasted on a cancellation.",
            "",
            "Task 9 fits no predictive feature pipeline. The Stage 1 leakage register was inspected and remains untouched: `prep_time_min`, `rider_load`, `delivery_time_min`, `cancelled` and `refund_issued` are excluded, restaurant frequency is learned from training data only, linear models use `drop=\"first\"`, and tree models keep full one-hot encoding. These leak-free decisions will be reused from the existing `src/features.py` code path in later tasks.",
            "",
            "### Training class counts",
            "",
            train_table,
            "",
            "### Test class counts",
            "",
            test_table,
            "",
            "The test counts and rates above are reporting-only diagnostics. They were not used for fitting, feature selection, tuning, threshold choice or model selection.",
            "",
            "### Never-cancelled dummy classifier",
            "",
            f"The training majority class is `{majority_class}`, which is `not cancelled`. A `DummyClassifier(strategy='most_frequent')` fitted to the training labels alone always predicts that class on both datasets.",
            "",
            dummy_table,
            "",
            "Accuracy alone is therefore insufficient for cancellation prediction because the dummy is highly accurate while identifying no positive cancellations.",
            "",
            "### No-skill precision-recall AUC",
            "",
            baseline_table,
            "",
            "A no-skill classifier's precision-recall baseline equals the positive-class prevalence because its expected precision is the positive-class rate regardless of the threshold. The reference above is derived from the training positive rate only, never from test prevalence.",
            "",
            "### Metric choice (exactly two sentences)",
            "",
            *[f"- {sentence}" for sentence in metric_sentences],
            "",
            "### Stage 1 completion evidence",
            "",
            markdown_table(
                ["Evidence", "Value"],
                [
                    ("Artefact path", ARTIFACT_PATH.as_posix()),
                    ("Artefact size", f"{artifact_size} bytes"),
                    ("Artefact SHA-256", artifact_hash),
                    ("Stage 1 report unchanged", verification["Stage 1 and Part A files unchanged"]),
                ],
            ),
            "",
            "### Task 9 verification",
            "",
            verification_table,
            END_MARKER,
        ]
    )


def write_report(section):
    """Create the Stage 2 report or replace only the Task 9 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if START_MARKER in existing and END_MARKER in existing:
            before, remainder = existing.split(START_MARKER, 1)
            _, after = remainder.split(END_MARKER, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 9 diagnostics, verify assertions, then write the report."""
    protected_hashes_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    eta_report_before = ETA_REPORT_PATH.read_text(encoding="utf-8")
    prior_work = verify_prior_work(eta_report_before, protected_hashes_before)
    print(f"Stage 1 artefact bytes: {prior_work['artifact_size']}")
    print(f"Stage 1 artefact sha256: {prior_work['artifact_hash']}")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568 and len(test) == 2392
    assert train["order_id"].is_unique and test["order_id"].is_unique

    train_summary = class_summary(train, "Training set", "data/train.csv")
    test_summary = class_summary(test, "Test set", "data/test.csv")

    y_train = train["cancelled"].astype(int)
    y_test_reporting = test["cancelled"].astype(int)
    assert POSITIVE_LABEL == 1 and NEGATIVE_LABEL == 0
    majority_class = int(y_train.value_counts().idxmax())
    assert majority_class == NEGATIVE_LABEL

    # The only fit in this script uses training labels; the test label series is
    # named for reporting and is never passed to fit or to any search object.
    X_dummy_train = np.zeros((len(y_train), 1))
    X_dummy_test_reporting = np.zeros((len(y_test_reporting), 1))
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_dummy_train, y_train)

    train_predictions = dummy.predict(X_dummy_train)
    test_predictions = dummy.predict(X_dummy_test_reporting)
    assert set(np.unique(train_predictions)) == {majority_class}
    assert set(np.unique(test_predictions)) == {majority_class}

    dummy_train_accuracy = float(accuracy_score(y_train, train_predictions))
    dummy_test_accuracy = float(accuracy_score(y_test_reporting, test_predictions))
    manual_train_accuracy = float(np.mean(train_predictions == y_train.to_numpy()))
    manual_test_accuracy = float(
        np.mean(test_predictions == y_test_reporting.to_numpy())
    )
    assert abs(dummy_train_accuracy - manual_train_accuracy) <= TOLERANCE
    assert abs(dummy_test_accuracy - manual_test_accuracy) <= TOLERANCE

    no_skill_pr_auc = float(y_train.mean())
    assert abs(no_skill_pr_auc - train_summary["positive"] / train_summary["total"]) <= TOLERANCE
    assert abs(no_skill_pr_auc - test_summary["positive"] / test_summary["total"]) > TOLERANCE

    ast_checks = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert ast_checks["passed"], (
        f"Unsafe test use or forbidden search call: {ast_checks}"
    )

    verification = {
        "cancelled has only expected binary labels": (
            train_summary["observed_labels"] == EXPECTED_LABELS
            and test_summary["observed_labels"] == EXPECTED_LABELS
        ),
        "Positive class is cancelled=1": POSITIVE_LABEL == 1 and NEGATIVE_LABEL == 0,
        "Class counts sum to each dataset total": (
            train_summary["positive"] + train_summary["negative"]
            == train_summary["total"]
            and test_summary["positive"] + test_summary["negative"]
            == test_summary["total"]
        ),
        "Percentages sum to 100 within tolerance": (
            abs(
                train_summary["positive_pct"]
                + train_summary["negative_pct"]
                - 100.0
            )
            <= TOLERANCE
            and abs(
                test_summary["positive_pct"] + test_summary["negative_pct"] - 100.0
            )
            <= TOLERANCE
        ),
        "Dummy always predicts the majority class": (
            majority_class == 0
            and set(np.unique(train_predictions)) == {majority_class}
            and set(np.unique(test_predictions)) == {majority_class}
        ),
        "Dummy accuracy calculated correctly": (
            abs(dummy_train_accuracy - manual_train_accuracy) <= TOLERANCE
            and abs(dummy_test_accuracy - manual_test_accuracy) <= TOLERANCE
        ),
        "No-skill PR-AUC equals training positive rate": (
            abs(no_skill_pr_auc - train_summary["positive"] / train_summary["total"])
            <= TOLERANCE
        ),
        "No test data used for fitting, selection or tuning": ast_checks["passed"],
        "Stage 1 and Part A files unchanged": prior_work["unchanged"],
        "Stage 1 artifact evidence verified": (
            prior_work["artifact_size"] == 3658
            and prior_work["artifact_hash"] == EXPECTED_STAGE1_ARTIFACT_HASH
        ),
    }
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    print(f"train: total={train_summary['total']} positive={train_summary['positive']} negative={train_summary['negative']} positive_pct={train_summary['positive_pct']:.6f} negative_pct={train_summary['negative_pct']:.6f}")
    print(f"test:  total={test_summary['total']} positive={test_summary['positive']} negative={test_summary['negative']} positive_pct={test_summary['positive_pct']:.6f} negative_pct={test_summary['negative_pct']:.6f}")
    print(f"majority class: {majority_class}")
    print(f"dummy train accuracy: {dummy_train_accuracy:.6f} ({100 * dummy_train_accuracy:.6f}%)")
    print(f"dummy test accuracy:  {dummy_test_accuracy:.6f} ({100 * dummy_test_accuracy:.6f}%)")
    print(f"no-skill PR-AUC: {no_skill_pr_auc:.6f}")
    print(f"fit call arguments: {ast_checks['fit_args']}")
    print(f"forbidden search/feature-selection calls: {ast_checks['findings']}")
    for key, value in verification.items():
        print(f"check {key}: {value}")

    section = build_report_section(
        train_summary,
        test_summary,
        majority_class,
        dummy_train_accuracy,
        dummy_test_accuracy,
        no_skill_pr_auc,
        prior_work["artifact_size"],
        prior_work["artifact_hash"],
        verification,
    )
    write_report(section)
    final_hashes = {path: sha256_file(path) for path in PROTECTED_FILES}
    assert final_hashes == protected_hashes_before, "Protected files changed during Task 9."
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    assert report_after.count(START_MARKER) == 1
    assert report_after.count(END_MARKER) == 1
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
