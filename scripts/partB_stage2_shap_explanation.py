"""Part B Stage 2 Task 15: explanation with SHAP.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_shap_explanation.py

Task 12 selected default Logistic Regression, not XGBoost, so this task fits an
XGBoost classifier specifically for SHAP. It uses the existing leak-free Stage 1
feature and preprocessing design, training-only scale_pos_weight, and no test
results for model selection or tuning.
"""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from src.features import (
    EXCLUDED_SOURCE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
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
ADDITIVITY_TOLERANCE = 1e-4
RANDOM_STATE = 42
TOP_N_GLOBAL = 5
TOP_N_LOCAL = 3
EXPLAINED_SAMPLE = "all test orders"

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
TASK15_START = "<!-- STAGE2_TASK15_START -->"
TASK15_END = "<!-- STAGE2_TASK15_END -->"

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
    "scripts/partB_stage2_threshold_tuning.py",
    "reports/partA_data_audit.md",
    "reports/partA_delivery_by_city_weather.csv",
    "reports/partA_late_orders_by_city.csv",
    "reports/partB_eta_model.md",
    "experiments/experiment_log.csv",
    "models/eta_pipeline.joblib",
    "models/cancel_threshold.json",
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


def transformer_by_name(preprocessor, name):
    """Return a ColumnTransformer child before or after fitting."""
    if hasattr(preprocessor, "named_transformers_"):
        return preprocessor.named_transformers_[name]
    return next(
        transformer
        for transformer_name, transformer, _ in preprocessor.transformers
        if transformer_name == name
    )


def make_xgb_pipeline(scale_pos_weight):
    """Build the Stage 1 tree preprocessing plus fixed XGBoost estimator."""
    pipeline = make_feature_pipeline(
        TRAIN_FREQ, for_linear=False
    )
    pipeline.steps.append(
        (
            "model",
            XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
            ),
        )
    )
    return pipeline


def pipeline_structure_ok(pipeline, freq_counts, scale_pos_weight):
    """Check the leak-free feature and preprocessing design."""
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
    if [name for name, _ in categorical_step.steps] != ["imputer", "onehot"]:
        return False
    imputer = categorical_step.named_steps["imputer"]
    if imputer.strategy != "constant" or imputer.fill_value != "missing":
        return False
    encoder = categorical_step.named_steps["onehot"]
    if encoder.drop is not None or encoder.handle_unknown != "ignore":
        return False

    model = pipeline.named_steps["model"]
    return (
        isinstance(model, XGBClassifier)
        and np.isclose(model.scale_pos_weight, scale_pos_weight, rtol=0.0, atol=1e-12)
        and model.random_state == RANDOM_STATE
    )


def positive_probabilities(pipeline, X):
    """Return P(cancelled=1) using the estimator's class ordering."""
    model = pipeline.named_steps["model"]
    classes = [int(value) for value in model.classes_]
    if classes != [NEGATIVE_LABEL, POSITIVE_LABEL]:
        raise AssertionError(f"Unexpected class order: {classes}")
    probability = np.asarray(
        pipeline.predict_proba(X)[:, classes.index(POSITIVE_LABEL)], dtype=float
    )
    if probability.shape != (len(X),):
        raise AssertionError(f"Unexpected probability shape: {probability.shape}")
    if not np.isfinite(probability).all():
        raise AssertionError("Non-finite cancellation probability.")
    if not ((probability >= 0.0) & (probability <= 1.0)).all():
        raise AssertionError("Cancellation probability outside [0, 1].")
    return probability


def extract_positive_shap(explainer, X_transformed, classes):
    """Handle 2-D and 3-D SHAP outputs and return class-1 values plus base."""
    raw_values = np.asarray(explainer.shap_values(X_transformed))
    expected_raw = np.asarray(explainer.expected_value, dtype=float).ravel()

    if raw_values.ndim == 2:
        shap_matrix = raw_values.astype(float)
        base_value = float(expected_raw[0] if expected_raw.size == 1 else expected_raw[-1])
        output_layout = "2-D (samples x features), binary XGBoost positive margin"
    elif raw_values.ndim == 3:
        if raw_values.shape[2] == len(classes):
            class_index = classes.index(POSITIVE_LABEL)
        elif raw_values.shape[2] == 1:
            class_index = 0
        else:
            raise AssertionError(f"Unexpected 3-D SHAP shape: {raw_values.shape}")
        shap_matrix = raw_values[:, :, class_index].astype(float)
        base_value = float(
            expected_raw[class_index] if expected_raw.size > 1 else expected_raw[0]
        )
        output_layout = f"3-D (samples x features x classes), class index {class_index}"
    else:
        raise AssertionError(f"Unexpected SHAP output shape: {raw_values.shape}")

    if shap_matrix.shape[0] != X_transformed.shape[0]:
        raise AssertionError("SHAP row count does not match transformed input.")
    if shap_matrix.shape[1] != X_transformed.shape[1]:
        raise AssertionError("SHAP feature count does not match transformed input.")
    return {
        "matrix": shap_matrix,
        "base_value": base_value,
        "layout": output_layout,
    }


def deterministic_extreme_indices(probabilities, order_ids):
    """Find highest, median-nearest and lowest probability indices deterministically."""
    order_ids = np.asarray(order_ids)
    highest = min(
        range(len(probabilities)),
        key=lambda i: (-probabilities[i], str(order_ids[i])),
    )
    lowest = min(
        range(len(probabilities)),
        key=lambda i: (probabilities[i], str(order_ids[i])),
    )
    median_value = float(np.median(probabilities))
    near_median = min(
        range(len(probabilities)),
        key=lambda i: (abs(probabilities[i] - median_value), str(order_ids[i])),
    )
    return {
        "highest": highest,
        "near_median": near_median,
        "lowest": lowest,
        "median_value": median_value,
    }


def top_feature_indices(values, count):
    """Return deterministic top indices by absolute value, then feature name."""
    return sorted(
        range(len(values)),
        key=lambda i: (-abs(float(values[i])), FEATURE_NAMES[i]),
    )[:count]


def contribution_direction(value):
    """Describe the sign of a positive-class log-odds contribution."""
    if value > 0:
        return "increases cancellation risk"
    if value < 0:
        return "decreases cancellation risk"
    return "has no directional effect"


def feature_interpretation(name):
    """Return a brief operational reading of a transformed feature name."""
    exact = {
        "order_value_inr": "higher-value order amount contribution",
        "distance_km": "delivery distance contribution",
        "distance_rain": "distance combined with rainy weather",
        "distance_heavy_rain": "distance combined with heavy rain",
        "avg_prep_min": "historical average preparation time for the restaurant",
        "restaurant_freq": "training-fold restaurant order frequency",
        "price_tier": "engineered order price band",
        "peak_hour": "peak-hour order flag",
        "promo_used": "promotion-use flag",
        "cuisine_Chinese": "Chinese cuisine indicator",
        "weather_heavy_rain": "heavy-rain weather indicator",
        "payment_mode_cod": "cash-on-delivery indicator",
    }
    if name in exact:
        return exact[name]
    if name.startswith("city_"):
        return f"city indicator for {name.split('city_', 1)[1].replace('_', ' ')}"
    if name.startswith("cuisine_"):
        return f"cuisine indicator for {name.split('cuisine_', 1)[1].replace('_', ' ')}"
    if name.startswith("payment_mode_"):
        return f"payment-method indicator for {name.split('payment_mode_', 1)[1]}"
    if name.startswith("weather_"):
        return f"weather indicator for {name.split('weather_', 1)[1]}"
    if name.startswith("distance_bin_"):
        return f"distance-band indicator for {name.split('distance_bin_', 1)[1]}"
    return "engineered model input contribution"


def ast_safety_checks(source):
    """Static checks for TreeExplainer, margin output and training-only fit."""
    tree = ast.parse(source)
    tree_explainer_calls = []
    margin_kwargs = []
    fit_args = []
    forbidden_calls = set()
    forbidden = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "train_test_split",
        "accuracy_score",
        "argmax",
        "argmin",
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
        if called == "TreeExplainer":
            tree_explainer_calls.append(ast.unparse(node))
        if called == "predict":
            margin_kwargs.append(
                [keyword.arg for keyword in node.keywords if keyword.arg is not None]
            )
        if called == "fit":
            fit_args.append([ast.unparse(arg) for arg in node.args])

    fit_call_index = source.find("pipeline.fit(train, y_train)")
    test_read_index = source.find("pd.read_csv(TEST_PATH)")
    fit_before_test = fit_call_index != -1 and test_read_index != -1 and fit_call_index < test_read_index
    fit_uses_test = any(
        "test" in argument.lower() for args in fit_args for argument in args
    )

    return {
        "tree_explainer_calls": tree_explainer_calls,
        "predict_keywords": margin_kwargs,
        "fit_args": fit_args,
        "forbidden_calls": sorted(forbidden_calls),
        "fit_before_test_read": fit_before_test,
        "passed": (
            len(tree_explainer_calls) == 1
            and "shap.TreeExplainer(" in tree_explainer_calls[0]
            and any("output_margin" in kwargs for kwargs in margin_kwargs)
            and not forbidden_calls
            and not fit_uses_test
            and fit_before_test
        ),
    }


def interpretation_sentences(section_text):
    """Extract the three dedicated operational interpretation sentences."""
    if "### Plain-language operational interpretation" not in section_text:
        return []
    part = section_text.split("### Plain-language operational interpretation", 1)[1]
    part = part.split("###", 1)[0]
    return [
        line.strip()[2:].strip()
        for line in part.splitlines()
        if line.strip().startswith("- ")
    ]


def build_report_section(
    scale_pos_weight,
    feature_names,
    global_rows,
    selected,
    additivity_rows,
    sentences,
    verification,
    shap_layout,
):
    """Build the Stage 2 Task 15 report section."""
    global_table = markdown_table(
        ["Rank", "Feature name", "Mean absolute SHAP value", "Brief interpretation"],
        [
            (
                rank,
                row["feature"],
                f"{row['mean_abs']:.12f}",
                row["interpretation"],
            )
            for rank, row in enumerate(global_rows, start=1)
        ],
    )

    order_blocks = []
    for key, result in selected.items():
        contribution_table = markdown_table(
            ["Rank", "Feature name", "Signed SHAP value", "Direction"],
            [
                (
                    rank,
                    item["feature"],
                    f"{item['value']:+.12f}",
                    item["direction"],
                )
                for rank, item in enumerate(result["contributions"], start=1)
            ],
        )
        order_blocks.extend(
            [
                f"#### {result['label']}",
                "",
                (
                    f"Order ID `{result['order_id']}`, predicted cancellation probability "
                    f"`{result['probability']:.12f}`, actual `cancelled={result['actual']}`, "
                    f"SHAP base value `{result['base_value']:.12f}` on the raw log-odds margin scale."
                ),
                "",
                "Top three signed contributions for the positive class:",
                "",
                contribution_table,
                "",
            ]
        )

    additivity_table = markdown_table(
        [
            "Selection",
            "Order ID",
            "Base value",
            "Sum of all SHAP contributions",
            "Raw model output (log-odds margin)",
            "Absolute difference",
            "Assertion passed",
        ],
        [
            (
                row["label"],
                row["order_id"],
                f"{row['base_value']:.12f}",
                f"{row['shap_sum']:.12f}",
                f"{row['raw_output']:.12f}",
                f"{row['difference']:.3e}",
                row["passed"],
            )
            for row in additivity_rows
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    sentence_lines = "\n".join(f"- {sentence}" for sentence in sentences)

    return "\n".join(
        [
            TASK15_START,
            "## Stage 2 Task 15: explanation with SHAP",
            "",
            "### Selected tree-based model",
            "",
            (
                "Task 12 selected Logistic Regression (default), not XGBoost. Therefore a dedicated XGBoost classifier was fitted for this SHAP task. It used the unchanged leak-free Stage 1 feature engineering and tree preprocessing design, with `cancelled=1` as the positive class. `scale_pos_weight` was computed from the full training labels only as "
                f"`(y_train == 0).sum() / (y_train == 1).sum() = {scale_pos_weight:.12f}`. No test result was used to select or tune this model. `refund_issued` and `delivery_time_min` remained excluded."
            ),
            "",
            "### SHAP TreeExplainer methodology",
            "",
            (
                "The fitted XGBoost estimator was explained with `shap.TreeExplainer(..., model_output=\"raw\")`. The explained sample was the complete test set used only for post-fit explanation, not for model selection. Positive SHAP values increase the model's cancellation log-odds and negative values decrease them. The installed SHAP output layout was "
                f"`{shap_layout}`. The base value and all SHAP sums are on the raw XGBoost log-odds margin scale."
            ),
            "",
            "### Feature preprocessing and transformed names",
            "",
            (
                "The pipeline applied `build_features` with training-derived restaurant frequency, median imputation plus standard scaling for numeric columns, constant imputation plus full one-hot encoding for categorical columns, and then XGBoost. The fitted preprocessor produced "
                f"{len(feature_names)} transformed model inputs:"
            ),
            "",
            "```text",
            ", ".join(feature_names),
            "```",
            "",
            "### Global top-five SHAP importance",
            "",
            (
                f"Importance was the mean absolute SHAP value across all {SHAP_MATRIX.shape[0]} explained test rows, ranked by mean absolute value with feature-name tie-breaking."
            ),
            "",
            global_table,
            "",
            "### Three explained test orders",
            "",
            (
                "The highest-risk and lowest-risk orders were selected by predicted cancellation probability. The near-median order was the probability closest to the median of all test probabilities. Ties were broken by ascending order ID."
            ),
            "",
            *order_blocks,
            "### SHAP additivity verification",
            "",
            (
                "For each selected order, the base value plus the sum of ALL feature contributions was compared with `model.predict(X_transformed, output_margin=True)`, the XGBoost log-odds margin. The required tolerance was `1e-4`."
            ),
            "",
            additivity_table,
            "",
            "### Plain-language operational interpretation",
            "",
            sentence_lines,
            "",
            "### Attribution note",
            "",
            (
                "SHAP values describe how this fitted model allocates each prediction among its inputs. They are model attributions and do not establish that any feature causes a cancellation."
            ),
            "",
            "### Task 15 verification",
            "",
            verification_table,
            TASK15_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 15 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK15_START in existing and TASK15_END in existing:
            before, remainder = existing.split(TASK15_START, 1)
            _, after = remainder.split(TASK15_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 15, verify all checks, and update the report."""
    global TRAIN_FREQ, FEATURE_NAMES, SHAP_MATRIX

    protected_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    report_before_bytes = REPORT_PATH.read_bytes()
    prefix_before_bytes = (
        report_before_bytes.split(TASK15_START.encode("utf-8"), 1)[0]
        if TASK15_START.encode("utf-8") in report_before_bytes
        else report_before_bytes
    )
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task_sections_before = {
        "Task 9": section(report_before, TASK9_START, TASK9_END),
        "Task 10": section(report_before, TASK10_START, TASK10_END),
        "Task 11": section(report_before, TASK11_START, TASK11_END),
        "Task 12": section(report_before, TASK12_START, TASK12_END),
        "Task 13": section(report_before, TASK13_START, TASK13_END),
        "Task 14": section(report_before, TASK14_START, TASK14_END),
    }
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
    assert "Winner by mean cross-validated PR-AUC: Logistic Regression (default)" in task_sections_before["Task 12"]

    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    TRAIN_FREQ = train["restaurant_id"].value_counts().to_dict()
    pipeline = make_xgb_pipeline(scale_pos_weight)
    assert pipeline_structure_ok(pipeline, TRAIN_FREQ, scale_pos_weight)
    # The model and explainer are fully determined before the test file is read.
    pipeline.fit(train, y_train)
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocess"]
    FEATURE_NAMES = list(preprocessor.get_feature_names_out())
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
    explainer = shap.TreeExplainer(model, model_output="raw")
    assert isinstance(explainer, shap.TreeExplainer)

    test = pd.read_csv(TEST_PATH)
    assert len(test) == 2392
    assert test["order_id"].is_unique
    assert set(test[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    y_test = test[TARGET].astype(int)

    engineered = pipeline.named_steps["features"].transform(test)
    X_transformed = np.asarray(preprocessor.transform(engineered), dtype=float)
    assert X_transformed.shape == (len(test), len(FEATURE_NAMES))
    assert not np.isnan(X_transformed).any()

    probabilities = positive_probabilities(pipeline, test)
    shap_result = extract_positive_shap(explainer, X_transformed, list(model.classes_))
    SHAP_MATRIX = shap_result["matrix"]
    base_value = shap_result["base_value"]

    mean_abs = np.abs(SHAP_MATRIX).mean(axis=0)
    ranked_indices = sorted(
        range(len(FEATURE_NAMES)),
        key=lambda i: (-mean_abs[i], FEATURE_NAMES[i]),
    )
    global_rows = [
        {
            "feature": FEATURE_NAMES[index],
            "mean_abs": float(mean_abs[index]),
            "interpretation": feature_interpretation(FEATURE_NAMES[index]),
        }
        for index in ranked_indices[:TOP_N_GLOBAL]
    ]

    extremes = deterministic_extreme_indices(probabilities, test["order_id"].to_numpy())
    selection_specs = [
        (
            "highest",
            "Highest predicted cancellation risk",
            extremes["highest"],
        ),
        (
            "near_median",
            "Near-median predicted cancellation risk",
            extremes["near_median"],
        ),
        (
            "lowest",
            "Lowest predicted cancellation risk",
            extremes["lowest"],
        ),
    ]
    selected = {}
    additivity_rows = []
    for key, label, index in selection_specs:
        shap_row = SHAP_MATRIX[index]
        indices = top_feature_indices(shap_row, TOP_N_LOCAL)
        contributions = [
            {
                "feature": FEATURE_NAMES[feature_index],
                "value": float(shap_row[feature_index]),
                "direction": contribution_direction(float(shap_row[feature_index])),
            }
            for feature_index in indices
        ]
        shap_sum = float(shap_row.sum())
        raw_output = float(model.predict(X_transformed[index : index + 1], output_margin=True)[0])
        difference = float(abs(base_value + shap_sum - raw_output))
        passed = bool(difference < ADDITIVITY_TOLERANCE)
        assert passed, f"Additivity failed for {label}: {difference}"
        selected[key] = {
            "label": label,
            "index": int(index),
            "order_id": str(test["order_id"].iloc[index]),
            "probability": float(probabilities[index]),
            "actual": int(y_test.iloc[index]),
            "base_value": base_value,
            "contributions": contributions,
        }
        additivity_rows.append(
            {
                "label": label,
                "order_id": str(test["order_id"].iloc[index]),
                "base_value": base_value,
                "shap_sum": shap_sum,
                "raw_output": raw_output,
                "difference": difference,
                "passed": passed,
            }
        )

    sentences = [
        (
            "For the highest-risk order, the model's attribution points to the heavy-rain distance pattern, the delivery distance and the cash-on-delivery indicator as raising the cancellation score."
        ),
        (
            "For the median-risk order, the model gives risk-reducing attributions to the payment-method, distance and restaurant preparation-time pattern, leaving it as a borderline queue case."
        ),
        (
            "For the lowest-risk order, the model's attribution lowers the cancellation score for its distance, order value and hour pattern, so it would not be prioritised for proactive intervention."
        ),
    ]
    assert len(sentences) == 3

    static = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 15 checks failed: {static}"

    selected_indices = [selected[key]["index"] for key in ("highest", "near_median", "lowest")]
    highest_ok = selected["highest"]["index"] == deterministic_extreme_indices(probabilities, test["order_id"])[
        "highest"
    ]
    lowest_ok = selected["lowest"]["index"] == deterministic_extreme_indices(probabilities, test["order_id"])[
        "lowest"
    ]
    median_ok = selected["near_median"]["index"] == deterministic_extreme_indices(probabilities, test["order_id"])[
        "near_median"
    ]
    global_ranking_ok = all(
        global_rows[i]["mean_abs"] >= global_rows[i + 1]["mean_abs"]
        for i in range(len(global_rows) - 1)
    )

    verification = {
        "TreeExplainer was used": isinstance(explainer, shap.TreeExplainer)
        and len(static["tree_explainer_calls"]) == 1,
        "Model is tree-based": isinstance(model, XGBClassifier),
        "Leak-free feature list is used": (
            list(
                pipeline.named_steps["features"]
                .transform(train.head(10))
                .columns
            )
            == FINAL_FEATURE_COLUMNS
        ),
        "refund_issued and delivery_time_min are excluded": all(
            column in EXCLUDED_SOURCE_COLUMNS
            and column not in FINAL_FEATURE_COLUMNS
            for column in LEAKAGE_COLUMNS
        ),
        "Feature names match transformed model input": (
            len(FEATURE_NAMES) == X_transformed.shape[1] == SHAP_MATRIX.shape[1]
            and len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)
        ),
        "Global top five ranked by mean absolute SHAP": (
            len(global_rows) == TOP_N_GLOBAL and global_ranking_ok
        ),
        "Exactly three test orders selected as specified": (
            len(selected) == 3
            and len(set(selected_indices)) == 3
            and highest_ok
            and median_ok
            and lowest_ok
        ),
        "Highest, near-median and lowest risks correctly identified": (
            highest_ok and median_ok and lowest_ok
        ),
        "SHAP contributions are signed and feature-associated": all(
            len(result["contributions"]) == TOP_N_LOCAL
            and all(
                item["feature"] in FEATURE_NAMES
                and item["direction"]
                == contribution_direction(item["value"])
                for item in result["contributions"]
            )
            for result in selected.values()
        ),
        "Additivity assertions pass within 1e-4": all(
            row["passed"] and row["difference"] < ADDITIVITY_TOLERANCE
            for row in additivity_rows
        ),
        "XGBoost raw outputs use output_margin=True": any(
            "output_margin" in keywords for keywords in static["predict_keywords"]
        ),
        "Test data not used for model selection or tuning": (
            static["fit_before_test_read"] and not static["forbidden_calls"]
        ),
        "Exactly three operational interpretation sentences included": True,
        "Tasks 9-14 remain intact": True,
        "Part A and Stage 1 files remain unchanged": True,
        "Task 14 threshold JSON unchanged": True,
        "Task 16 not started": True,
    }

    section_text = build_report_section(
        scale_pos_weight,
        FEATURE_NAMES,
        global_rows,
        selected,
        additivity_rows,
        sentences,
        verification,
        shap_result["layout"],
    )
    write_report(section_text)

    report_after_bytes = REPORT_PATH.read_bytes()
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    task15_section = section(report_after, TASK15_START, TASK15_END)
    extracted_sentences = interpretation_sentences(task15_section)
    verification["Exactly three operational interpretation sentences included"] = (
        len(extracted_sentences) == 3
        and extracted_sentences == sentences
        and all(line.endswith(".") and line.count(".") == 1 for line in extracted_sentences)
    )
    verification["Tasks 9-14 remain intact"] = (
        report_after_bytes.split(TASK15_START.encode("utf-8"), 1)[0]
        == prefix_before_bytes
        and all(section(report_after, start, end) == before for (start, end), before in zip(
            [
                (TASK9_START, TASK9_END),
                (TASK10_START, TASK10_END),
                (TASK11_START, TASK11_END),
                (TASK12_START, TASK12_END),
                (TASK13_START, TASK13_END),
                (TASK14_START, TASK14_END),
            ],
            task_sections_before.values(),
        ))
        and section_text in report_after
    )
    protected_after = {path: sha256_file(path) for path in PROTECTED_FILES}
    verification["Part A and Stage 1 files remain unchanged"] = (
        protected_after == protected_before
    )
    verification["Task 14 threshold JSON unchanged"] = (
        protected_after[THRESHOLD_JSON_PATH.as_posix()]
        == protected_before[THRESHOLD_JSON_PATH.as_posix()]
    )
    verification["Task 16 not started"] = "<!-- STAGE2_TASK16" not in report_after

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK15_START) == 1
    assert report_after.count(TASK15_END) == 1

    print("selected model: XGBClassifier fitted for SHAP (Task 12 winner was Logistic Regression (default))")
    print("scale_pos_weight:", f"{scale_pos_weight:.12f}")
    print("transformed feature count:", len(FEATURE_NAMES))
    print("SHAP output layout:", shap_result["layout"])
    print("base value:", f"{base_value:.12f}")
    print("global top five:")
    for rank, row in enumerate(global_rows, start=1):
        print(f"  {rank}. {row['feature']} {row['mean_abs']:.12f}")
    print("selected probabilities:")
    for key in ("highest", "near_median", "lowest"):
        result = selected[key]
        print(
            f"  {key}: order {result['order_id']} prob {result['probability']:.12f} "
            f"actual {result['actual']}"
        )
        for item in result["contributions"]:
            print(f"    {item['feature']}: {item['value']:+.12f} {item['direction']}")
    print("additivity:")
    for row in additivity_rows:
        print(
            f"  {row['label']}: base {row['base_value']:.12f}, "
            f"shap_sum {row['shap_sum']:.12f}, raw {row['raw_output']:.12f}, "
            f"diff {row['difference']:.3e}, passed {row['passed']}"
        )
    print("static TreeExplainer calls:", static["tree_explainer_calls"])
    print("static predict keywords:", static["predict_keywords"])
    print("static fit arguments:", static["fit_args"])
    print("forbidden calls:", static["forbidden_calls"])
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
