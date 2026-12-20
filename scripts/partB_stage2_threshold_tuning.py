"""Part B Stage 2 Task 14: threshold tuning by business cost.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_threshold_tuning.py

The Task 12 winning approach (default Logistic Regression) generates training
out-of-fold probabilities. A business-cost sweep selects one fixed threshold
using only those training probabilities; the test set is read afterwards and
used only for reporting.
"""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model._logistic import LogisticRegression
from sklearn.metrics._classification import confusion_matrix
from sklearn.model_selection._split import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing._data import StandardScaler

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
THRESHOLD_JSON_PATH = Path("models/cancel_threshold.json")

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
FN_COST = 120
FP_COST = 15
COST_UNIT = "INR per 1,000 orders"
DEFAULT_THRESHOLD = 0.5
N_SPLITS = 5
SHUFFLE = True
RANDOM_STATE = 42
THRESHOLD_STEPS = list(range(5, 96))
TASK12_WINNER = "Logistic Regression (default)"
TASK12_WINNER_PR_AUC = 0.215371

TASK9_START = "<!-- STAGE2_TASK9_START -->"
TASK9_END = "<!-- STAGE2_TASK9_END -->"
TASK10_START = "<!-- STAGE2_TASK10_START -->"
TASK10_END = "<!-- STAGE2_TASK10_END -->"
TASK11_START = "<!-- STAGE2_TASK11_START -->"
TASK11_END = "<!-- STAGE2_TASK11_END -->"
TASK12_START = "<!-- STAGE2_TASK12_START -->"
TASK12_END = "<!-- STAGE2_TASK12_END -->"
TASK13_START = "<!-- STAGE2_TASK13_START -->"
TASK13_END = "<!-- STAGE2_TASK13_END -->"
TASK14_START = "<!-- STAGE2_TASK14_START -->"
TASK14_END = "<!-- STAGE2_TASK14_END -->"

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
    "scripts/partB_stage2_logistic_regression.py",
    "scripts/partB_stage2_resampling_cv.py",
    "scripts/partB_stage2_interpretable_tree.py",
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


def transformer_by_name(preprocessor, name):
    """Return a ColumnTransformer child before or after fitting."""
    if hasattr(preprocessor, "named_transformers_"):
        return preprocessor.named_transformers_[name]
    return next(
        transformer
        for transformer_name, transformer, _ in preprocessor.transformers
        if transformer_name == name
    )


def make_pipeline(freq_counts):
    """Build the Task 12 winning pipeline with default logistic regression."""
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    pipeline.steps.append(("model", LogisticRegression()))
    return pipeline


def pipeline_structure_ok(pipeline, freq_counts):
    """Check the exact Stage 1 design and Task 12 winning estimator."""
    if not isinstance(pipeline, Pipeline):
        return False
    if [name for name, _ in pipeline.steps] != ["features", "preprocess", "model"]:
        return False

    feature_step = pipeline.named_steps["features"]
    if feature_step.func is not build_features:
        return False
    if feature_step.kw_args.get("freq_counts") != freq_counts:
        return False

    preprocessor = pipeline.named_steps["preprocess"]
    numeric_step = transformer_by_name(preprocessor, "num")
    categorical_step = transformer_by_name(preprocessor, "cat")
    if [name for name, _ in numeric_step.steps] != ["imputer", "scaler"]:
        return False
    if numeric_step.named_steps["imputer"].strategy != "median":
        return False
    if not isinstance(numeric_step.named_steps["scaler"], StandardScaler):
        return False
    if [name for name, _ in categorical_step.steps] != ["imputer", "onehot"]:
        return False
    imputer = categorical_step.named_steps["imputer"]
    if imputer.strategy != "constant" or imputer.fill_value != "missing":
        return False
    encoder = categorical_step.named_steps["onehot"]
    if encoder.drop != "first" or encoder.handle_unknown != "ignore":
        return False

    model = pipeline.named_steps["model"]
    return isinstance(model, LogisticRegression) and (
        model.get_params() == LogisticRegression().get_params()
    )


def positive_probabilities(pipeline, X):
    """Return P(cancelled=1) using the fitted estimator's class ordering."""
    estimator = pipeline.named_steps["model"]
    classes = [int(value) for value in estimator.classes_]
    if classes != [NEGATIVE_LABEL, POSITIVE_LABEL]:
        raise AssertionError(f"Unexpected class order: {classes}")
    positive_index = classes.index(POSITIVE_LABEL)
    probability_matrix = pipeline.predict_proba(X)
    probability = np.asarray(probability_matrix[:, positive_index], dtype=float)
    if probability.shape != (len(X),):
        raise AssertionError(f"Unexpected probability shape: {probability.shape}")
    if not np.isfinite(probability).all():
        raise AssertionError("Non-finite positive-class probability.")
    if not ((probability >= 0.0) & (probability <= 1.0)).all():
        raise AssertionError("Probability outside [0, 1].")
    return probability


def generate_oof_probabilities(train, y):
    """Generate exactly one out-of-fold training probability per order."""
    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=SHUFFLE, random_state=RANDOM_STATE
    )
    folds = list(splitter.split(np.zeros((len(train), 1)), y))
    oof = np.full(len(train), np.nan, dtype=float)
    assignment_counts = np.zeros(len(train), dtype=int)
    fold_records = []

    for fold_number, (train_index, valid_index) in enumerate(folds, start=1):
        train_fold = train.iloc[train_index]
        y_train_fold = y.iloc[train_index]
        valid_fold = train.iloc[valid_index]
        freq_counts = train_fold["restaurant_id"].value_counts().to_dict()
        pipeline = make_pipeline(freq_counts)
        assert pipeline_structure_ok(pipeline, freq_counts)
        pipeline.fit(train_fold, y_train_fold)
        assert hasattr(pipeline.named_steps["preprocess"], "named_transformers_")

        probability = positive_probabilities(pipeline, valid_fold)
        assert len(probability) == len(valid_index)
        oof[valid_index] = probability
        assignment_counts[valid_index] += 1
        fold_records.append(
            {
                "fold": fold_number,
                "train_rows": len(train_index),
                "validation_rows": len(valid_index),
                "freq_counts": freq_counts,
                "freq_counts_match_fold": (
                    freq_counts
                    == train_fold["restaurant_id"].value_counts().to_dict()
                ),
                "pipeline_steps": [name for name, _ in pipeline.steps],
                "fitted_preprocessor": hasattr(
                    pipeline.named_steps["preprocess"], "named_transformers_"
                ),
            }
        )

    assert not np.isnan(oof).any()
    assert np.all(assignment_counts == 1)
    assert ((oof >= 0.0) & (oof <= 1.0)).all()
    return {
        "oof": oof,
        "assignment_counts": assignment_counts,
        "folds": folds,
        "fold_records": fold_records,
        "splitter": splitter,
    }


def cost_metrics(cells, n_orders):
    """Compute business cost from confusion-matrix cells."""
    tn, fp, fn, tp = cells
    total_cost = FN_COST * fn + FP_COST * fp
    cost_per_1000 = total_cost / n_orders * 1000.0
    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "total_cost": int(total_cost),
        "cost_per_1000": float(cost_per_1000),
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
    }


def select_threshold_from_oof(oof, y):
    """Sweep thresholds and choose the minimum-cost training OOF threshold."""
    rows = []
    n_orders = len(y)
    for step in THRESHOLD_STEPS:
        threshold = step / 100.0
        prediction = (oof >= threshold).astype(int)
        cells = tuple(
            int(value)
            for value in confusion_matrix(
                y, prediction, labels=[NEGATIVE_LABEL, POSITIVE_LABEL]
            ).ravel()
        )
        metrics = cost_metrics(cells, n_orders)
        rows.append({"threshold": round(threshold, 2), **metrics})

    minimum_cost = min(row["total_cost"] for row in rows)
    tied = [row for row in rows if row["total_cost"] == minimum_cost]
    # Deterministic rule: among equal minimum costs prefer higher recall, then
    # higher precision, then the lowest threshold.
    selected = sorted(
        tied,
        key=lambda row: (-row["recall"], -row["precision"], row["threshold"]),
    )[0]
    return {
        "rows": rows,
        "selected": selected,
        "minimum_cost": minimum_cost,
        "tie_count": len(tied),
        "tied_thresholds": [row["threshold"] for row in tied],
    }


def evaluate_threshold(y, probability, threshold):
    """Evaluate a fixed threshold without allowing any selection."""
    prediction = (probability >= threshold).astype(int)
    cells = tuple(
        int(value)
        for value in confusion_matrix(
            y, prediction, labels=[NEGATIVE_LABEL, POSITIVE_LABEL]
        ).ravel()
    )
    return {
        "threshold": float(threshold),
        "prediction": prediction,
        **cost_metrics(cells, len(y)),
    }


def threshold_payload(selection):
    """Build the JSON payload saved for later stages."""
    chosen = selection["selected"]
    return {
        "task": "Stage 2 Task 14",
        "selected_threshold": chosen["threshold"],
        "selected_model": TASK12_WINNER,
        "selection_basis": "training out-of-fold predicted probabilities only",
        "positive_class": POSITIVE_LABEL,
        "negative_class": NEGATIVE_LABEL,
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "cost_unit": COST_UNIT,
        "cost_formula": "total_cost = 120 * FN + 15 * FP; cost_per_1000 = total_cost / n_orders * 1000",
        "selection_method": "minimum training out-of-fold business cost; tie-break by highest recall, then highest precision, then lowest threshold",
        "minimum_oof_total_cost_inr": selection["minimum_cost"],
        "minimum_oof_cost_per_1000": chosen["cost_per_1000"],
        "tie_count": selection["tie_count"],
        "tied_thresholds": selection["tied_thresholds"],
        "cross_validation": {
            "method": "StratifiedKFold",
            "n_splits": N_SPLITS,
            "shuffle": SHUFFLE,
            "random_state": RANDOM_STATE,
        },
    }


def ast_safety_checks(source):
    """Static checks for training-only threshold selection."""
    tree = ast.parse(source)
    fit_args = []
    skf_kwargs = {}
    forbidden_calls = set()
    forbidden = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "KFold",
        "train_test_split",
        "accuracy_score",
        "argmax",
        "argmin",
    }
    known_names = {
        "N_SPLITS": N_SPLITS,
        "SHUFFLE": SHUFFLE,
        "RANDOM_STATE": RANDOM_STATE,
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
        if called == "StratifiedKFold":
            for keyword in node.keywords:
                if keyword.arg is None:
                    continue
                value_node = keyword.value
                if isinstance(value_node, ast.Name) and value_node.id in known_names:
                    skf_kwargs[keyword.arg] = known_names[value_node.id]
                else:
                    try:
                        skf_kwargs[keyword.arg] = ast.literal_eval(value_node)
                    except (ValueError, TypeError):
                        pass

    selection_function_source = ""
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and node.name == "select_threshold_from_oof"
        ):
            selection_function_source = ast.get_source_segment(source, node) or ""
            break

    select_call_index = source.find("selection = select_threshold_from_oof(")
    test_read_index = source.find("pd.read_csv(TEST_PATH)")
    selection_before_test = (
        select_call_index != -1
        and test_read_index != -1
        and select_call_index < test_read_index
    )
    fit_uses_test = any(
        "test" in argument.lower() for args in fit_args for argument in args
    )

    return {
        "fit_args": fit_args,
        "skf_kwargs": skf_kwargs,
        "forbidden_calls": sorted(forbidden_calls),
        "selection_function_mentions_test": "test" in selection_function_source.lower(),
        "selection_before_test_read": selection_before_test,
        "passed": (
            not forbidden_calls
            and not fit_uses_test
            and skf_kwargs
            == {
                "n_splits": N_SPLITS,
                "shuffle": SHUFFLE,
                "random_state": RANDOM_STATE,
            }
            and "test" not in selection_function_source.lower()
            and selection_before_test
        ),
    }


def sweep_rows_for_report(rows):
    """Render the complete reproducible threshold sweep table."""
    return [
        (
            f"{row['threshold']:.2f}",
            row["tp"],
            row["fp"],
            row["tn"],
            row["fn"],
            f"{row['total_cost']}",
            f"{row['cost_per_1000']:.6f}",
            f"{row['precision']:.6f}",
            f"{row['recall']:.6f}",
        )
        for row in rows
    ]


def build_report_section(
    selection,
    selected_test,
    default_test,
    oof_info,
    payload,
    verification,
):
    """Build the Stage 2 Task 14 report section."""
    sweep_table = markdown_table(
        [
            "Threshold",
            "TP",
            "FP",
            "TN",
            "FN",
            "Total cost (INR)",
            "Cost per 1,000 orders",
            "Precision",
            "Recall",
        ],
        sweep_rows_for_report(selection["rows"]),
    )
    test_table = markdown_table(
        [
            "Threshold",
            "TN",
            "FP",
            "FN",
            "TP",
            "Total cost (INR)",
            "Cost per 1,000 orders",
            "Precision",
            "Recall",
        ],
        [
            (
                "Selected"
                if result["threshold"] == selection["selected"]["threshold"]
                else f"{result['threshold']:.2f}",
                result["tn"],
                result["fp"],
                result["fn"],
                result["tp"],
                result["total_cost"],
                f"{result['cost_per_1000']:.6f}",
                f"{result['precision']:.6f}",
                f"{result['recall']:.6f}",
            )
            for result in (selected_test, default_test)
        ],
    )
    fold_table = markdown_table(
        ["Fold", "Training rows", "Validation rows", "Pipeline steps"],
        [
            (
                record["fold"],
                record["train_rows"],
                record["validation_rows"],
                " -> ".join(record["pipeline_steps"]),
            )
            for record in oof_info["fold_records"]
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    tie_text = (
        f"The minimum OOF cost was shared by {selection['tie_count']} threshold(s): "
        f"{selection['tied_thresholds']}. The documented deterministic rule was applied: "
        "choose the tied threshold with the highest recall, then highest precision, then "
        "the lowest threshold."
        if selection["tie_count"] > 1
        else "There was no cost tie at the minimum; the unique lowest-cost threshold was selected."
    )
    business_text = (
        f"At the selected threshold {selection['selected']['threshold']:.2f}, the test "
        f"cost is {selected_test['cost_per_1000']:.6f} per 1,000 orders versus "
        f"{default_test['cost_per_1000']:.6f} at 0.5. Test recall changes from "
        f"{default_test['recall']:.6f} to {selected_test['recall']:.6f}, and precision "
        f"from {default_test['precision']:.6f} to {selected_test['precision']:.6f}. "
        "This is a reporting-only comparison; it did not influence the threshold choice."
    )

    return "\n".join(
        [
            TASK14_START,
            "## Stage 2 Task 14: threshold tuning by business cost",
            "",
            "### Selected model",
            "",
            f"The selected approach is **{TASK12_WINNER}**, the Task 12 winner chosen by mean cross-validated PR-AUC `{TASK12_WINNER_PR_AUC:.6f}`. Task 12 called the top two approaches a near-tie, but the stated criterion still selected this model. No test result was used to change it. The same Stage 1 `build_features` pipeline, fold-derived restaurant frequency, median imputation, standard scaling, constant imputation and `OneHotEncoder(drop=\"first\", handle_unknown=\"ignore\")` design were reused unchanged, with `cancelled=1` positive.",
            "",
            "### Out-of-fold training probabilities",
            "",
            "Predictions were generated with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `data/train.csv` only. The folds were created once. For each fold, a fresh complete pipeline was fitted only on that fold's training rows; restaurant frequency was recomputed from those same rows. The fitted pipeline produced positive-class probabilities for its untouched validation fold. The probability column was selected by checking `model.classes_`, verified as `[0, 1]`. The winning approach has no SMOTE step, so no validation fold or test row was oversampled. Every training order received exactly one out-of-fold probability; no test data was read until after the threshold was selected.",
            "",
            fold_table,
            "",
            "### Business cost and threshold sweep",
            "",
            "For every threshold, predictions came from `P(cancelled) >= threshold`. Total cost was `120 * FN + 15 * FP`, and cost per 1,000 orders was `(total cost / number of orders) * 1000`. All 91 thresholds from 0.05 through 0.95 inclusive, in 0.01 increments, were evaluated on the training OOF probabilities:",
            "",
            sweep_table,
            "",
            f"**Selected threshold: {selection['selected']['threshold']:.2f}**. Minimum OOF cost was `{selection['minimum_cost']}` INR total, or `{selection['selected']['cost_per_1000']:.6f}` INR per 1,000 orders. {tie_text}",
            "",
            "### Test evaluation at the fixed threshold",
            "",
            "After threshold selection, the winning pipeline was refitted on the complete training set and applied once to the test set. The selected threshold and the default 0.5 threshold were both evaluated only for reporting:",
            "",
            test_table,
            "",
            business_text,
            "",
            "The test metrics above are reporting-only and did not influence threshold selection.",
            "",
            "### Saved threshold",
            "",
            f"The selected threshold was saved to `models/cancel_threshold.json` and reloaded successfully. The JSON records the selected threshold, positive class, FN/FP costs, cost unit, selection method and CV configuration:",
            "",
            "```json",
            json.dumps(payload, indent=2),
            "```",
            "",
            "### Task 14 verification",
            "",
            verification_table,
            TASK14_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 14 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK14_START in existing and TASK14_END in existing:
            before, remainder = existing.split(TASK14_START, 1)
            _, after = remainder.split(TASK14_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 14, save the threshold, verify checks and update the report."""
    protected_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    report_before_bytes = REPORT_PATH.read_bytes()
    prefix_before_bytes = (
        report_before_bytes.split(TASK14_START.encode("utf-8"), 1)[0]
        if TASK14_START.encode("utf-8") in report_before_bytes
        else report_before_bytes
    )
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task9_before = section(report_before, TASK9_START, TASK9_END)
    task10_before = section(report_before, TASK10_START, TASK10_END)
    task11_before = section(report_before, TASK11_START, TASK11_END)
    task12_before = section(report_before, TASK12_START, TASK12_END)
    task13_before = section(report_before, TASK13_START, TASK13_END)
    eta_report = ETA_REPORT_PATH.read_text(encoding="utf-8")

    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert set(train[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    y_train = train[TARGET].astype(int)

    for column in LEAKAGE_COLUMNS + PRESERVED_EXCLUSIONS:
        assert column in EXCLUDED_SOURCE_COLUMNS
        assert column not in FINAL_FEATURE_COLUMNS
    assert "| prep_time_min | Excluded | Not reliably known |" in eta_report
    assert "| rider_load | Excluded | Not reliably known |" in eta_report
    assert (
        f"Winner by mean cross-validated PR-AUC: {TASK12_WINNER}" in task12_before
    )

    oof_info = generate_oof_probabilities(train, y_train)
    selection = select_threshold_from_oof(oof_info["oof"], y_train)
    selected_threshold = selection["selected"]["threshold"]

    # The test file is deliberately read only after threshold selection.
    test = pd.read_csv(TEST_PATH)
    assert len(test) == 2392
    assert test["order_id"].is_unique
    assert set(test[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    y_test = test[TARGET].astype(int)

    full_freq = train["restaurant_id"].value_counts().to_dict()
    final_pipeline = make_pipeline(full_freq)
    assert pipeline_structure_ok(final_pipeline, full_freq)
    final_pipeline.fit(train, y_train)
    assert hasattr(final_pipeline.named_steps["preprocess"], "named_transformers_")
    test_probability = positive_probabilities(final_pipeline, test)

    selected_test = evaluate_threshold(y_test, test_probability, selected_threshold)
    default_test = evaluate_threshold(y_test, test_probability, DEFAULT_THRESHOLD)

    payload = threshold_payload(selection)
    THRESHOLD_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    THRESHOLD_JSON_PATH.write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    reloaded_payload = json.loads(THRESHOLD_JSON_PATH.read_text(encoding="utf-8"))

    static = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 14 checks failed: {static}"

    cost_formula_ok = all(
        row["total_cost"] == FN_COST * row["fn"] + FP_COST * row["fp"]
        and np.isclose(
            row["cost_per_1000"],
            row["total_cost"] / len(y_train) * 1000.0,
            rtol=0.0,
            atol=1e-12,
        )
        for row in selection["rows"]
    )
    min_cost_ok = all(
        row["total_cost"] >= selection["minimum_cost"] for row in selection["rows"]
    ) and selection["selected"]["total_cost"] == selection["minimum_cost"]
    tie_ok = selection["tie_count"] == sum(
        row["total_cost"] == selection["minimum_cost"] for row in selection["rows"]
    )
    test_metrics_ok = all(
        np.array_equal(
            (test_probability >= result["threshold"]).astype(int),
            result["prediction"],
        )
        and result["total_cost"]
        == FN_COST * result["fn"] + FP_COST * result["fp"]
        and np.isclose(
            result["cost_per_1000"],
            result["total_cost"] / len(y_test) * 1000.0,
            rtol=0.0,
            atol=1e-12,
        )
        for result in (selected_test, default_test)
    )

    verification = {
        "All training rows have exactly one OOF probability": (
            not np.isnan(oof_info["oof"]).any()
            and np.all(oof_info["assignment_counts"] == 1)
        ),
        "No missing or duplicate OOF predictions": (
            len(oof_info["oof"]) == len(train)
            and np.all(oof_info["assignment_counts"] == 1)
        ),
        "StratifiedKFold uses 5 folds, shuffle=True and random_state=42": (
            oof_info["splitter"].n_splits == N_SPLITS
            and oof_info["splitter"].shuffle is True
            and oof_info["splitter"].random_state == RANDOM_STATE
            and static["skf_kwargs"]
            == {
                "n_splits": N_SPLITS,
                "shuffle": SHUFFLE,
                "random_state": RANDOM_STATE,
            }
        ),
        "Complete preprocessing fitted within each fold": (
            all(record["fitted_preprocessor"] for record in oof_info["fold_records"])
            and all(
                record["freq_counts_match_fold"]
                for record in oof_info["fold_records"]
            )
            and all(
                record["pipeline_steps"] == ["features", "preprocess", "model"]
                for record in oof_info["fold_records"]
            )
        ),
        "SMOTE not applicable and absent from winning pipeline": all(
            record["pipeline_steps"] == ["features", "preprocess", "model"]
            for record in oof_info["fold_records"]
        )
        and [name for name, _ in final_pipeline.steps]
        == ["features", "preprocess", "model"],
        "All 91 thresholds evaluated": (
            len(selection["rows"]) == 91
            and selection["rows"][0]["threshold"] == 0.05
            and selection["rows"][-1]["threshold"] == 0.95
            and [row["threshold"] for row in selection["rows"]]
            == [step / 100.0 for step in THRESHOLD_STEPS]
        ),
        "Cost formula is correct": cost_formula_ok,
        "Threshold selected only using OOF training predictions": (
            min_cost_ok
            and tie_ok
            and not static["selection_function_mentions_test"]
        ),
        "Test data not used during threshold selection": (
            static["selection_before_test_read"]
            and static["passed"]
        ),
        "Test metrics at both thresholds computed correctly": test_metrics_ok,
        "JSON exists, is valid and reloads successfully": (
            THRESHOLD_JSON_PATH.exists()
            and reloaded_payload == payload
            and reloaded_payload["selected_threshold"] == selected_threshold
            and reloaded_payload["positive_class"] == POSITIVE_LABEL
            and reloaded_payload["false_negative_cost_inr"] == FN_COST
            and reloaded_payload["false_positive_cost_inr"] == FP_COST
            and reloaded_payload["cost_unit"] == COST_UNIT
        ),
        "Task 12 winning model unchanged": TASK12_WINNER in task12_before
        and pipeline_structure_ok(final_pipeline, full_freq),
        "Leakage features excluded": all(
            column in EXCLUDED_SOURCE_COLUMNS
            and column not in FINAL_FEATURE_COLUMNS
            for column in LEAKAGE_COLUMNS
        ),
        "Tasks 9-13 remain intact": True,
        "Part A and Stage 1 files remain unchanged": True,
        "Task 15 not started": True,
    }

    section_text = build_report_section(
        selection,
        selected_test,
        default_test,
        oof_info,
        payload,
        verification,
    )
    write_report(section_text)

    report_after_bytes = REPORT_PATH.read_bytes()
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    verification["Tasks 9-13 remain intact"] = (
        report_after_bytes.split(TASK14_START.encode("utf-8"), 1)[0]
        == prefix_before_bytes
        and section(report_after, TASK9_START, TASK9_END) == task9_before
        and section(report_after, TASK10_START, TASK10_END) == task10_before
        and section(report_after, TASK11_START, TASK11_END) == task11_before
        and section(report_after, TASK12_START, TASK12_END) == task12_before
        and section(report_after, TASK13_START, TASK13_END) == task13_before
        and section_text in report_after
    )
    protected_after = {path: sha256_file(path) for path in PROTECTED_FILES}
    verification["Part A and Stage 1 files remain unchanged"] = (
        protected_after == protected_before
    )
    verification["Task 15 not started"] = "<!-- STAGE2_TASK15" not in report_after

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK14_START) == 1
    assert report_after.count(TASK14_END) == 1

    print("selected model:", TASK12_WINNER)
    print("CV config:", oof_info["splitter"].n_splits, oof_info["splitter"].shuffle, oof_info["splitter"].random_state)
    print("OOF assignment counts unique:", sorted(set(oof_info["assignment_counts"].tolist())))
    print("selected threshold:", f"{selected_threshold:.2f}")
    print("minimum OOF total cost:", selection["minimum_cost"])
    print("minimum OOF cost per 1000:", f"{selection['selected']['cost_per_1000']:.6f}")
    print("tie count:", selection["tie_count"])
    print("tied thresholds:", selection["tied_thresholds"])
    print("static fit arguments:", static["fit_args"])
    print("static skf kwargs:", static["skf_kwargs"])
    print("forbidden calls:", static["forbidden_calls"])
    print("saved JSON:")
    print(json.dumps(reloaded_payload, indent=2))
    print("full threshold sweep:")
    print(
        markdown_table(
            [
                "Threshold",
                "TP",
                "FP",
                "TN",
                "FN",
                "Total cost (INR)",
                "Cost per 1,000 orders",
                "Precision",
                "Recall",
            ],
            sweep_rows_for_report(selection["rows"]),
        )
    )
    print("test comparison:")
    print(
        markdown_table(
            [
                "Threshold",
                "TN",
                "FP",
                "FN",
                "TP",
                "Total cost (INR)",
                "Cost per 1,000 orders",
                "Precision",
                "Recall",
            ],
            [
                (
                    "Selected"
                    if result["threshold"] == selection["selected"]["threshold"]
                    else f"{result['threshold']:.2f}",
                    result["tn"],
                    result["fp"],
                    result["fn"],
                    result["tp"],
                    result["total_cost"],
                    f"{result['cost_per_1000']:.6f}",
                    f"{result['precision']:.6f}",
                    f"{result['recall']:.6f}",
                )
                for result in (selected_test, default_test)
            ],
        )
    )
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {REPORT_PATH}")
    print(f"saved {THRESHOLD_JSON_PATH}")


if __name__ == "__main__":
    main()
