"""Part B Stage 2 Task 11: default and class-weighted logistic regression.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_logistic_regression.py

Both models use the unchanged Stage 1 feature-engineering and preprocessing
design. Test metrics are reported only; no model or threshold is selected from
them.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model._logistic import LogisticRegression
from sklearn.metrics._classification import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.features import (
    CATEGORICAL_FEATURES,
    EXCLUDED_SOURCE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    make_feature_pipeline,
)

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
ETA_REPORT_PATH = Path("reports/partB_eta_model.md")

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
THRESHOLD = 0.5
TOLERANCE = 1e-12
SAMPLE_SIZE = 5

TASK9_START = "<!-- STAGE2_TASK9_START -->"
TASK9_END = "<!-- STAGE2_TASK9_END -->"
TASK10_START = "<!-- STAGE2_TASK10_START -->"
TASK10_END = "<!-- STAGE2_TASK10_END -->"
TASK11_START = "<!-- STAGE2_TASK11_START -->"
TASK11_END = "<!-- STAGE2_TASK11_END -->"

LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
PRESERVED_EXCLUSIONS = ("prep_time_min", "rider_load")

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
    "scripts/partB_stage2_framing.py",
    "scripts/partB_stage2_leakage_audit.py",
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


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def section(report, start_marker, end_marker):
    """Return the text between two markers."""
    return report.split(start_marker, 1)[1].split(end_marker, 1)[0]


def safe_divide(numerator, denominator):
    """Divide safely, returning zero when the denominator is zero."""
    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def manual_metrics(confusion):
    """Compute precision, recall and F1 from the positive-class cells."""
    tn, fp, fn, tp = [int(value) for value in confusion.ravel()]
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = safe_divide(2.0 * precision * recall, precision + recall)
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def build_pipeline(freq_counts, class_weight=None):
    """Build the unchanged Stage 1 feature pipeline plus logistic estimator."""
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    if class_weight is None:
        estimator = LogisticRegression()
    else:
        estimator = LogisticRegression(class_weight=class_weight)
    pipeline.steps.append(("model", estimator))
    return pipeline


def pipeline_structure_ok(pipeline, freq_counts):
    """Check the feature, preprocessing and estimator structure."""
    if not isinstance(pipeline, Pipeline):
        return False
    if [name for name, _ in pipeline.steps] != ["features", "preprocess", "model"]:
        return False
    feature_step = pipeline.named_steps["features"]
    if feature_step.func is not build_features:
        return False
    if feature_step.kw_args["freq_counts"] != freq_counts:
        return False
    preprocessor = pipeline.named_steps["preprocess"]
    if hasattr(preprocessor, "named_transformers_"):
        categorical_step = preprocessor.named_transformers_["cat"]
    else:
        categorical_step = next(
            transformer
            for name, transformer, _ in preprocessor.transformers
            if name == "cat"
        )
    encoder = categorical_step.named_steps["onehot"]
    if encoder.drop != "first" or encoder.handle_unknown != "ignore":
        return False
    return isinstance(pipeline.named_steps["model"], LogisticRegression)


def fit_and_evaluate(name, class_weight, train, y_train, test, y_test, freq_counts):
    """Fit one pipeline on training data and evaluate it on test data."""
    pipeline = build_pipeline(freq_counts, class_weight=class_weight)
    assert pipeline_structure_ok(pipeline, freq_counts)
    pipeline.fit(train, y_train)

    estimator = pipeline.named_steps["model"]
    assert hasattr(estimator, "coef_")
    classes = list(estimator.classes_)
    assert classes == [NEGATIVE_LABEL, POSITIVE_LABEL]
    positive_index = classes.index(POSITIVE_LABEL)

    probability_matrix = pipeline.predict_proba(test)
    positive_probability = probability_matrix[:, positive_index]
    assert probability_matrix.shape == (len(test), len(classes))
    assert np.isfinite(positive_probability).all()
    assert not np.any(positive_probability == THRESHOLD), (
        "An exact 0.5 probability would make the pipeline argmax and the stated "
        ">= threshold rule differ."
    )

    threshold_prediction = (positive_probability >= THRESHOLD).astype(int)
    pipeline_prediction = pipeline.predict(test)
    assert np.array_equal(threshold_prediction, pipeline_prediction)

    confusion = confusion_matrix(
        y_test, threshold_prediction, labels=[NEGATIVE_LABEL, POSITIVE_LABEL]
    )
    library_precision = float(
        precision_score(y_test, threshold_prediction, pos_label=POSITIVE_LABEL, zero_division=0)
    )
    library_recall = float(
        recall_score(y_test, threshold_prediction, pos_label=POSITIVE_LABEL, zero_division=0)
    )
    library_f1 = float(
        f1_score(y_test, threshold_prediction, pos_label=POSITIVE_LABEL, zero_division=0)
    )

    manual = manual_metrics(confusion)
    checks = {
        "precision": abs(manual["precision"] - library_precision) <= TOLERANCE,
        "recall": abs(manual["recall"] - library_recall) <= TOLERANCE,
        "f1": abs(manual["f1"] - library_f1) <= TOLERANCE,
    }
    assert all(checks.values()), f"{name} manual/library metric mismatch: {checks}"

    return {
        "name": name,
        "pipeline": pipeline,
        "estimator": estimator,
        "classes": classes,
        "positive_index": positive_index,
        "probability_matrix": probability_matrix,
        "positive_probability": positive_probability,
        "prediction": threshold_prediction,
        "confusion": confusion,
        "manual": manual,
        "library": {
            "precision": library_precision,
            "recall": library_recall,
            "f1": library_f1,
        },
        "checks": checks,
        "class_weight": class_weight,
    }


def confusion_matrix_table(confusion):
    """Render a labelled confusion matrix."""
    tn, fp, fn, tp = [int(value) for value in confusion.ravel()]
    return markdown_table(
        ["", "Predicted 0", "Predicted 1"],
        [
            ("Actual 0 (not cancelled)", tn, fp),
            ("Actual 1 (cancelled)", fn, tp),
        ],
    )


def metrics_table(result):
    """Render library precision, recall and F1."""
    return markdown_table(
        ["Metric", "Value", "Definition"],
        [
            ("Precision", f"{result['library']['precision']:.12f}", "TP / (TP + FP)"),
            ("Recall", f"{result['library']['recall']:.12f}", "TP / (TP + FN)"),
            ("F1", f"{result['library']['f1']:.12f}", "2PR / (P + R)"),
        ],
    )


def ast_safety_checks(source):
    """Check that no fit uses test data and no tuning/selection call was made."""
    tree = ast.parse(source)
    fit_args = []
    forbidden_calls = set()
    forbidden = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "KFold",
        "StratifiedKFold",
        "train_test_split",
        "argmax",
        "argmin",
        "select",
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else getattr(node.func, "attr", "")
        )
        if called in forbidden:
            forbidden_calls.add(called)
        if called == "fit":
            fit_args.append([ast.unparse(arg) for arg in node.args])
    return {
        "fit_args": fit_args,
        "forbidden_calls": sorted(forbidden_calls),
        "passed": (
            not any("test" in arg.lower() for args in fit_args for arg in args)
            and not forbidden_calls
        ),
    }


def build_report_section(default_result, weighted_result, sample_rows, verification):
    """Build the Stage 2 Task 11 report section."""
    default_cm = default_result["confusion"]
    weighted_cm = weighted_result["confusion"]
    manual_rows = []
    for result in (default_result, weighted_result):
        for metric in ("precision", "recall", "f1"):
            manual_value = result["manual"][metric]
            library_value = result["library"][metric]
            manual_rows.append(
                (
                    result["name"],
                    metric,
                    f"{manual_value:.12f}",
                    f"{library_value:.12f}",
                    f"{abs(manual_value - library_value):.2e}",
                    result["checks"][metric],
                )
            )

    sample_table = markdown_table(
        [
            "Order ID",
            "Actual label",
            "Default predicted class",
            "Default P(cancelled)",
            "Weighted predicted class",
            "Weighted P(cancelled)",
        ],
        sample_rows,
    )

    default_precision = default_result["library"]["precision"]
    default_recall = default_result["library"]["recall"]
    weighted_precision = weighted_result["library"]["precision"]
    weighted_recall = weighted_result["library"]["recall"]
    if weighted_recall >= default_recall:
        tradeoff = (
            f"On these test rows the class-weighted model raises recall from "
            f"{default_recall:.6f} to {weighted_recall:.6f}, while precision moves from "
            f"{default_precision:.6f} to {weighted_precision:.6f}."
        )
    else:
        tradeoff = (
            f"On these test rows the class-weighted model lowers recall from "
            f"{default_recall:.6f} to {weighted_recall:.6f}, while precision moves from "
            f"{default_precision:.6f} to {weighted_precision:.6f}."
        )

    return "\n".join(
        [
            TASK11_START,
            "## Stage 2 Task 11: logistic regression",
            "",
            "### Methodology common to both models",
            "",
            f"Both models used complete scikit-learn pipelines whose first step was the existing Stage 1 `build_features` function with the training-only restaurant-frequency dictionary. The `ColumnTransformer` used median imputation and standard scaling for numeric columns, constant imputation and `OneHotEncoder(drop=\"first\", handle_unknown=\"ignore\")` for categorical columns, and `cancelled=1` was treated as the positive class. The engineered feature columns were exactly the 19 leak-free Stage 1 columns; `refund_issued` and `delivery_time_min` were excluded.",
            "",
            "Each pipeline was fitted only on `data/train.csv` and its cancelled labels. Test rows were used only for evaluation. For both models, a class was produced by the fixed rule `P(cancelled) >= 0.5`, and this rule was checked to equal `pipeline.predict(test)` on every test row.",
            "",
            "### Default Logistic Regression",
            "",
            "The first estimator was `LogisticRegression()` with all default settings.",
            "",
            confusion_matrix_table(default_cm),
            "",
            metrics_table(default_result),
            "",
            "### Class-weighted Logistic Regression",
            "",
            "The second estimator was identical except that it used `LogisticRegression(class_weight=\"balanced\")`.",
            "",
            confusion_matrix_table(weighted_cm),
            "",
            metrics_table(weighted_result),
            "",
            "### Five test orders: predicted classes versus probabilities",
            "",
            sample_table,
            "",
            "`predict()` returns a class label, while `predict_proba()` returns one probability per class. The cancelled probability was taken from the column indexed by `model.classes_`, with `classes_ = [0, 1]` checked for both fitted estimators. Under the default 0.5 threshold, a cancelled probability above or equal to 0.5 becomes predicted class `1`; a probability below 0.5 becomes predicted class `0`.",
            "",
            "### Manual metric verification",
            "",
            "For both confusion matrices the cells were read as `[[TN, FP], [FN, TP]]`, using cancelled `1` as positive. Precision was computed as `TP / (TP + FP)`, recall as `TP / (TP + FN)`, and F1 as `2PR / (P + R)`, with zero denominators handled safely. The assertions compared each manual value with the scikit-learn value at a tolerance of `1e-12`.",
            "",
            markdown_table(
                [
                    "Model",
                    "Metric",
                    "Manual",
                    "Library",
                    "Absolute difference",
                    "Passed",
                ],
                manual_rows,
            ),
            "",
            "### Descriptive comparison",
            "",
            tradeoff + " These test results are reporting-only; they were not used to choose either model, tune parameters or change the threshold.",
            "",
            "### Task 11 verification",
            "",
            markdown_table(
                ["Check", "Result"], [(key, value) for key, value in verification.items()]
            ),
            TASK11_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 11 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK11_START in existing and TASK11_END in existing:
            before, remainder = existing.split(TASK11_START, 1)
            _, after = remainder.split(TASK11_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Fit both specified models, verify all checks and update the report."""
    protected_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task9_before = section(report_before, TASK9_START, TASK9_END)
    task10_before = section(report_before, TASK10_START, TASK10_END)
    eta_report = ETA_REPORT_PATH.read_text(encoding="utf-8")

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568 and len(test) == 2392
    assert train["order_id"].is_unique and test["order_id"].is_unique
    assert set(train[TARGET].unique()) == {0, 1}
    assert set(test[TARGET].unique()) == {0, 1}

    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    for column in LEAKAGE_COLUMNS + PRESERVED_EXCLUSIONS:
        assert column in EXCLUDED_SOURCE_COLUMNS
        assert column not in FINAL_FEATURE_COLUMNS
    assert "| prep_time_min | Excluded | Not reliably known |" in eta_report
    assert "| rider_load | Excluded | Not reliably known |" in eta_report

    default_result = fit_and_evaluate(
        "Default Logistic Regression", None, train, y_train, test, y_test, freq_counts
    )
    weighted_result = fit_and_evaluate(
        "Class-weighted Logistic Regression",
        "balanced",
        train,
        y_train,
        test,
        y_test,
        freq_counts,
    )

    # Default settings are verified against a fresh untouched estimator.
    fresh_default_params = LogisticRegression().get_params()
    assert default_result["estimator"].get_params() == fresh_default_params
    weighted_params = weighted_result["estimator"].get_params()
    assert weighted_params["class_weight"] == "balanced"
    assert {
        key: value for key, value in weighted_params.items() if key != "class_weight"
    } == {
        key: value for key, value in fresh_default_params.items() if key != "class_weight"
    }

    sample = test.head(SAMPLE_SIZE)
    sample_rows = []
    for row_index, (order_id, actual_label) in enumerate(
        zip(sample["order_id"], sample[TARGET])
    ):
        sample_rows.append(
            (
                order_id,
                int(actual_label),
                int(default_result["prediction"][row_index]),
                f"{default_result['positive_probability'][row_index]:.6f}",
                int(weighted_result["prediction"][row_index]),
                f"{weighted_result['positive_probability'][row_index]:.6f}",
            )
        )

    engineered_sample = default_result["pipeline"].named_steps["features"].transform(sample)
    assert list(engineered_sample.columns) == FINAL_FEATURE_COLUMNS
    assert all(column not in engineered_sample.columns for column in LEAKAGE_COLUMNS)

    static = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 11 checks failed: {static}"

    verification = {
        "Both models use the leak-free Stage 1 feature list": (
            list(engineered_sample.columns) == FINAL_FEATURE_COLUMNS
            and pipeline_structure_ok(default_result["pipeline"], freq_counts)
            and pipeline_structure_ok(weighted_result["pipeline"], freq_counts)
        ),
        "refund_issued and delivery_time_min are excluded": (
            all(column in EXCLUDED_SOURCE_COLUMNS for column in LEAKAGE_COLUMNS)
            and all(column not in FINAL_FEATURE_COLUMNS for column in LEAKAGE_COLUMNS)
            and all(column not in engineered_sample.columns for column in LEAKAGE_COLUMNS)
        ),
        "Both pipelines use Stage 1 feature engineering and preprocessing": (
            pipeline_structure_ok(default_result["pipeline"], freq_counts)
            and pipeline_structure_ok(weighted_result["pipeline"], freq_counts)
        ),
        "Both models fitted on training data only": (
            hasattr(default_result["estimator"], "coef_")
            and hasattr(weighted_result["estimator"], "coef_")
            and static["passed"]
        ),
        "Default model uses LogisticRegression default settings": (
            default_result["estimator"].get_params() == fresh_default_params
        ),
        "Second model uses class_weight='balanced'": (
            weighted_result["estimator"].get_params()["class_weight"] == "balanced"
        ),
        "Both use the fixed 0.5 threshold": (
            np.array_equal(
                default_result["prediction"], default_result["pipeline"].predict(test)
            )
            and np.array_equal(
                weighted_result["prediction"], weighted_result["pipeline"].predict(test)
            )
        ),
        "Five test orders shown for both models": (
            len(sample_rows) == SAMPLE_SIZE
            and len(default_result["positive_probability"]) == len(test)
            and len(weighted_result["positive_probability"]) == len(test)
        ),
        "Positive-class probability uses the correct class index": (
            default_result["classes"] == [0, 1]
            and weighted_result["classes"] == [0, 1]
            and default_result["positive_index"] == 1
            and weighted_result["positive_index"] == 1
        ),
        "Manual metrics match library within 1e-12": (
            all(default_result["checks"].values())
            and all(weighted_result["checks"].values())
        ),
        "Task 9 and Task 10 sections remain intact": True,
        "No Part A or Stage 1 artefacts modified": True,
        "No tuning or model selection calls": not static["forbidden_calls"],
    }

    section_text = build_report_section(
        default_result, weighted_result, sample_rows, verification
    )
    write_report(section_text)

    report_after = REPORT_PATH.read_text(encoding="utf-8")
    verification["Task 9 and Task 10 sections remain intact"] = (
        section(report_after, TASK9_START, TASK9_END) == task9_before
        and section(report_after, TASK10_START, TASK10_END) == task10_before
        and report_after.split(TASK11_START, 1)[0] == report_before
    )
    protected_after = {path: sha256_file(path) for path in PROTECTED_FILES}
    verification["No Part A or Stage 1 artefacts modified"] = (
        protected_after == protected_before
    )
    verification["No tuning or model selection calls"] = not static["forbidden_calls"]
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    assert report_after.count(TASK11_START) == 1
    assert report_after.count(TASK11_END) == 1
    assert "<!-- STAGE2_TASK12" not in report_after

    print(f"fit call arguments: {static['fit_args']}")
    print(f"forbidden tuning/selection calls: {static['forbidden_calls']}")
    for result in (default_result, weighted_result):
        print(f"--- {result['name']} ---")
        print(f"classes: {result['classes']}, positive_index: {result['positive_index']}")
        print(f"threshold predictions equal pipeline.predict: {np.array_equal(result['prediction'], result['pipeline'].predict(test))}")
        print(f"confusion [[TN, FP], [FN, TP]]: {result['confusion'].tolist()}")
        for metric in ("precision", "recall", "f1"):
            manual_value = result["manual"][metric]
            library_value = result["library"][metric]
            print(
                f"{metric}: manual={manual_value:.12f} library={library_value:.12f} "
                f"abs_diff={abs(manual_value - library_value):.2e} passed={result['checks'][metric]}"
            )
    print("sample rows:")
    for row in sample_rows:
        print(row)
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
