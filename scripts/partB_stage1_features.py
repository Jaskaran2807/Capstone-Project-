"""Run Part B Stage 1 Task 2: feature engineering and leakage register.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_features.py

Only the training split is used for fitting, feature checks and preprocessing
statistics. Test data is not used anywhere in this task.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import (
    CATEGORICAL_FEATURES,
    FINAL_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    make_feature_pipeline,
)

TRAIN_PATH = Path("data/train.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")

START_MARKER = "<!-- STAGE1_TASK2_START -->"
END_MARKER = "<!-- STAGE1_TASK2_END -->"

FORBIDDEN_FEATURES = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "prep_time_min",
    "rider_load",
    "delivery_time_min",
    "cancelled",
    "refund_issued",
    "is_value_outlier",
]


def load_training_only():
    """Load the existing training split and verify the target exists."""
    train = pd.read_csv(TRAIN_PATH)
    assert "delivery_time_min" in train.columns
    assert "restaurant_id" in train.columns
    assert "order_ts" in train.columns
    return train


def verify_feature_function(train, freq_counts):
    """Run executable checks on build_features using the training data."""
    features = build_features(train, freq_counts)

    checks = {}
    checks["feature_function_ran"] = len(features) == len(train)

    expected_hour = pd.to_datetime(train["order_ts"], errors="coerce").dt.hour
    checks["hour_correct"] = np.array_equal(
        features["hour"].to_numpy(), expected_hour.to_numpy(dtype=float)
    )
    expected_peak = expected_hour.isin([19, 20, 21]).astype(int)
    checks["peak_hour_correct"] = np.array_equal(
        features["peak_hour"].to_numpy(), expected_peak.to_numpy()
    )

    radians = 2 * np.pi * expected_hour.to_numpy(dtype=float) / 24.0
    sin_diff = float(np.max(np.abs(features["hour_sin"].to_numpy() - np.sin(radians))))
    cos_diff = float(np.max(np.abs(features["hour_cos"].to_numpy() - np.cos(radians))))
    checks["cyclic_features_correct"] = sin_diff < 1e-12 and cos_diff < 1e-12

    unseen = train.iloc[[0]].copy()
    unseen["restaurant_id"] = 999999
    unseen_features = build_features(unseen, freq_counts)
    unseen_freq = float(unseen_features.iloc[0]["restaurant_freq"])
    checks["unseen_restaurant_frequency_zero"] = unseen_freq == 0.0

    checks["interaction_features_exist"] = all(
        column in features.columns
        for column in ["distance_rain", "distance_heavy_rain"]
    )
    checks["binned_feature_exists"] = "distance_bin" in features.columns

    leaked = [column for column in FORBIDDEN_FEATURES if column in features.columns]
    checks["no_leakage_columns"] = not leaked

    exact_feature_order = list(features.columns) == FINAL_FEATURE_COLUMNS
    checks["feature_columns_are_explicit"] = exact_feature_order

    return features, checks, {
        "heart_max_diff": sin_diff,
        "cos_max_diff": cos_diff,
        "unseen_freq": unseen_freq,
        "leaked_columns": leaked,
        "peak_hour_rows": int(features["peak_hour"].sum()),
        "hour_min": int(features["hour"].min()),
        "hour_max": int(features["hour"].max()),
    }


def verify_pipelines(train, freq_counts):
    """Fit both pipelines on training data only and verify the rank check."""
    linear_pipe = make_feature_pipeline(freq_counts, for_linear=True)
    tree_pipe = make_feature_pipeline(freq_counts, for_linear=False)

    linear_X = linear_pipe.fit_transform(train)
    tree_pipe.fit(train)

    if hasattr(linear_X, "toarray"):
        linear_X = linear_X.toarray()
    linear_X = np.asarray(linear_X)

    design = np.column_stack([np.ones(len(linear_X)), linear_X])
    rank = int(np.linalg.matrix_rank(design))
    expected_rank = int(linear_X.shape[1] + 1)

    linear_onehot = (
        linear_pipe.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )
    tree_onehot = (
        tree_pipe.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )

    restored = pickle.loads(pickle.dumps(linear_pipe))
    restored_counts = restored.named_steps["features"].kw_args["freq_counts"]

    checks = {
        "features_step_is_first": linear_pipe.steps[0][0] == "features",
        "function_transformer_keeps_freq_counts": (
            linear_pipe.named_steps["features"].kw_args["freq_counts"] == freq_counts
        ),
        "pickle_round_trip_keeps_freq_counts": restored_counts == freq_counts,
        "linear_onehot_drop_first": linear_onehot.drop == "first",
        "tree_onehot_keeps_full_encoding": tree_onehot.drop is None,
        "unknown_categories_ignored": (
            linear_onehot.handle_unknown == "ignore"
            and tree_onehot.handle_unknown == "ignore"
        ),
        "full_rank_design": rank == expected_rank,
    }

    return {
        "linear_X": linear_X,
        "rank": rank,
        "expected_rank": expected_rank,
        "linear_shape": linear_X.shape,
        "tree_columns": int(tree_pipe.transform(train).shape[1]),
        "checks": checks,
        "linear_pipe": linear_pipe,
    }


def _markdown_table(headers, rows):
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def build_leakage_table():
    """Return the complete leakage register for the orders.csv columns."""
    rows = [
        ("order_id", "Excluded", "Known", "Identifier only; no stable predictive meaning."),
        ("customer_id", "Excluded", "Known", "Raw identifier; excluded to avoid memorising customers."),
        ("restaurant_id", "Excluded as raw ID", "Known", "Replaced by training-derived restaurant_freq; raw ID is arbitrary."),
        ("order_ts", "Excluded as raw text", "Known", "Hour, hour_sin, hour_cos and peak_hour are extracted from it."),
        ("city", "Kept", "Known", "Customer city is available when the estimate is shown."),
        ("items", "Kept", "Known", "Basket size is known at order placement."),
        ("order_value_inr", "Kept", "Known", "Basket value is known at order placement."),
        ("distance_km", "Kept", "Known", "Delivery distance is known when the estimate is shown."),
        ("prep_time_min", "Excluded", "Not reliably known", "This is the realised order-specific preparation time, not a quote-time input. Restaurant-level avg_prep_min from restaurants.csv is kept instead."),
        ("rider_load", "Excluded", "Not reliably known", "This reflects the eventual assigned rider's load after dispatch, so it is not safely available at quote time."),
        ("weather", "Kept", "Known", "Current/forecast weather is available at quote time."),
        ("payment_mode", "Kept", "Known", "Chosen payment mode is known at order placement."),
        ("promo_used", "Kept", "Known", "Promotion use is known at order placement."),
        ("delivery_time_min", "Excluded", "Not known", "This is the regression target."),
        ("cancelled", "Excluded", "Not known", "Future outcome after the estimate is shown."),
        ("refund_issued", "Excluded", "Not known", "Future outcome and explicit leakage risk."),
    ]
    return _markdown_table(
        ["orders.csv column", "Decision", "Known at estimate time?", "Reason"],
        rows,
    )


def build_report_section(results, feature_checks, pipeline_checks):
    """Build the Task 2 report section from computed values."""
    feature_table = _markdown_table(
        ["Feature group", "Created features", "Purpose"],
        [
            ("Restaurant join", "cuisine, rating, avg_prep_min, price_tier", "Static restaurant attributes joined from restaurants.csv."),
            ("Time", "hour, hour_sin, hour_cos, peak_hour", "Captures time-of-day and peak 19-21 window."),
            ("Frequency", "restaurant_freq", "Training-order count for the restaurant; unseen IDs get 0."),
            ("Interactions", "distance_rain, distance_heavy_rain", "Distance effect under rain and heavy rain."),
            ("Binned", "distance_bin", "Distance bands 0-5, 5-10, 10-15 and 15+ km."),
            ("Order features", "items, order_value_inr, distance_km, city, weather, payment_mode, promo_used", "Known quote-time order inputs."),
        ],
    )

    verification_rows = [
        ("build_features ran on training data", feature_checks["feature_function_ran"]),
        ("Restaurant join kept row count", feature_checks["feature_function_ran"]),
        ("Hour values correct", feature_checks["hour_correct"]),
        ("Peak-hour flag correct", feature_checks["peak_hour_correct"]),
        ("Sine/cosine correct", feature_checks["cyclic_features_correct"]),
        ("Unseen restaurant frequency is 0", feature_checks["unseen_restaurant_frequency_zero"]),
        ("Interaction features exist", feature_checks["interaction_features_exist"]),
        ("Binned feature exists", feature_checks["binned_feature_exists"]),
        ("No target/leakage columns in features", feature_checks["no_leakage_columns"]),
        ("Feature column list is explicit", feature_checks["feature_columns_are_explicit"]),
    ] + [(name, value) for name, value in pipeline_checks.items()]

    verification_table = _markdown_table(
        ["Check", "Result"], verification_rows
    )

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 2: feature engineering and leakage register",
            "",
            f"Only `data/train.csv` was used to fit preprocessing and to run these checks "
            f"({results['train_rows']} rows). Test data was not used for feature selection "
            "or fitting.",
            "",
            "### Engineered features",
            "",
            feature_table,
            "",
            "### Restaurant frequency encoding",
            "",
            "The dictionary was computed once from the full training set with "
            "`train[\"restaurant_id\"].value_counts().to_dict()`. It uses no target variable, "
            "so computing it once on all training rows is acceptable and avoids leakage. "
            "`build_features` maps each incoming restaurant ID through this dictionary and "
            "assigns 0 to an unseen ID. The dictionary is passed into the pipeline as "
            "`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`, "
            "so it travels inside any pickled pipeline and is never recomputed from new data.",
            "",
            "### Preprocessing design",
            "",
            "Every pipeline begins with the feature-engineering FunctionTransformer, followed "
            "by a ColumnTransformer. Numeric columns use median imputation and standard "
            "scaling. Categorical columns use constant-value imputation and one-hot encoding "
            "with `handle_unknown=\"ignore\"`. Linear-family models use "
            "`drop=\"first\"`; tree-based models keep full one-hot encoding. All statistics "
            "were fitted on training data only.",
            "",
            "### Linear design-matrix rank verification",
            "",
            f"Dense transformed training matrix shape: {results['linear_shape']}. "
            f"Calculated rank with intercept: {results['rank']}. "
            f"`X.shape[1] + 1`: {results['expected_rank']}. Full column rank confirmed: "
            f"{results['rank'] == results['expected_rank']}.",
            "",
            "### Verification checks",
            "",
            verification_table,
            "",
            f"Hour range observed: {results['hour_min']} to {results['hour_max']}. "
            f"Peak-hour rows: {results['peak_hour_rows']}. Sine maximum difference: "
            f"{results['heart_max_diff']:.12f}. Cosine maximum difference: "
            f"{results['cos_max_diff']:.12f}. Unseen restaurant frequency: "
            f"{results['unseen_freq']:.1f}. Leaked feature columns: "
            f"{results['leaked_columns']}.",
            "",
            "### Complete leakage register for orders.csv",
            "",
            build_leakage_table(),
            "",
            "`prep_time_min` is excluded because the recorded value is the realised "
            "order-specific preparation time, not reliably known when the estimate is shown; "
            "the joined restaurant-level `avg_prep_min` is kept instead. `rider_load` is "
            "excluded because it reflects the eventual assigned rider's load after dispatch. "
            "The Part E serving feature list must use exactly the retained engineered "
            "columns above and must not request `prep_time_min` or `rider_load`.",
            "",
            "`is_value_outlier` is not an `orders.csv` column; it is a Part A audit flag and "
            "is also excluded from the model features.",
            END_MARKER,
        ]
    )


def write_report(section):
    """Append Task 2 while preserving the existing Task 1 report."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
        if START_MARKER in report and END_MARKER in report:
            before, remainder = report.split(START_MARKER, 1)
            _, after = remainder.split(END_MARKER, 1)
            updated = before + section + after
        else:
            updated = report.rstrip("\n") + "\n\n" + section + "\n"
    else:
        updated = (
            "# Part B Stage 1: Delivery-Time (ETA) Regression Model\n\n"
            + section
            + "\n"
        )
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run all Task 2 checks, print results and update the report."""
    train = load_training_only()
    freq_counts = train["restaurant_id"].value_counts().to_dict()

    features, feature_checks, feature_results = verify_feature_function(
        train, freq_counts
    )
    pipeline = verify_pipelines(train, freq_counts)
    all_checks = {**feature_checks, **pipeline["checks"]}
    assert all(all_checks.values()), f"Failed checks: {[k for k, v in all_checks.items() if not v]}"

    results = {
        "train_rows": len(train),
        "feature_shape": features.shape,
        "linear_shape": pipeline["linear_shape"],
        "tree_columns": pipeline["tree_columns"],
        "rank": pipeline["rank"],
        "expected_rank": pipeline["expected_rank"],
        **feature_results,
    }

    print(f"train rows used: {results['train_rows']}")
    print(f"engineered feature matrix: {results['feature_shape']}")
    print(f"numeric features: {len(NUMERIC_FEATURES)}")
    print(f"categorical features: {len(CATEGORICAL_FEATURES)}")
    print(f"linear transformed matrix: {results['linear_shape']}")
    print(f"tree transformed columns: {results['tree_columns']}")
    print(f"linear design matrix rank: {results['rank']}")
    print(f"X.shape[1] + 1: {results['expected_rank']}")
    print(f"full rank: {results['rank'] == results['expected_rank']}")
    print(f"peak hour rows: {results['peak_hour_rows']}")
    print(f"hour range: {results['hour_min']} to {results['hour_max']}")
    print(f"unseen restaurant_freq: {results['unseen_freq']:.1f}")
    for name, value in all_checks.items():
        print(f"check {name}: {value}")

    write_report(build_report_section(results, feature_checks, pipeline["checks"]))
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
