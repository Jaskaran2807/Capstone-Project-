"""Part B Stage 1 Task 3: Linear Regression and KNN regressor.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_linear_knn.py

Only data/train.csv is used for fitting, cross-validation, coefficients and
model comparison. Test data is never read.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model._base import LinearRegression
from sklearn.model_selection._split import KFold
from sklearn.model_selection._validation import cross_validate
from sklearn.neighbors._regression import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_features,
    make_feature_pipeline,
)

TRAIN_PATH = Path("data/train.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")
TARGET = "delivery_time_min"

START_MARKER = "<!-- STAGE1_TASK3_START -->"
END_MARKER = "<!-- STAGE1_TASK3_END -->"

N_SPLITS = 5
SEED = 42
K_VALUES = list(range(3, 32, 2))


def load_training_only():
    """Load the existing Part A training split and target."""
    train = pd.read_csv(TRAIN_PATH)
    assert TARGET in train.columns
    assert len(train) == 9568
    assert train[TARGET].notna().all()
    return train


def frequency_counts(train):
    """Compute the unchanged Task 2 training-only frequency dictionary."""
    return train["restaurant_id"].value_counts().to_dict()


def make_linear_pipeline(freq_counts):
    """Return the Task 2 linear pipeline with Linear Regression appended."""
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    pipeline.steps.append(("model", LinearRegression()))
    return pipeline


def make_knn_pipeline(freq_counts, k):
    """Return a full-preprocessing KNN pipeline with standardised numeric features."""
    # Full one-hot encoding avoids giving an arbitrary baseline category a
    # privileged zero-distance representation under Euclidean distance.
    pipeline = make_feature_pipeline(freq_counts, for_linear=False)
    pipeline.steps.append(("model", KNeighborsRegressor(n_neighbors=k)))
    return pipeline


def neg_rmse(estimator, X, y):
    """scikit-learn scorer returning negative RMSE so higher is better."""
    predictions = estimator.predict(X)
    return -float(np.sqrt(np.mean((np.asarray(y) - np.asarray(predictions)) ** 2)))


def make_cv():
    """Build the required 5-fold shuffled cross-validation object."""
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    assert cv.get_n_splits() == N_SPLITS
    assert cv.shuffle is True and cv.random_state == SEED
    return cv


def cross_validated_rmse(pipeline, train, y, cv):
    """Fit the complete pipeline independently inside every CV fold."""
    result = cross_validate(
        pipeline,
        train,
        y,
        cv=cv,
        scoring=neg_rmse,
        return_train_score=False,
    )
    fold_scores = np.asarray(result["test_score"], dtype=float)
    assert fold_scores.shape == (N_SPLITS,)
    return fold_scores


def fit_linear_and_coefficients(train, freq_counts):
    """Fit Linear Regression on all training rows and extract coefficients."""
    pipeline = make_linear_pipeline(freq_counts)
    y = train[TARGET].to_numpy(dtype=float)
    pipeline.fit(train, y)

    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    coefficients = np.asarray(pipeline.named_steps["model"].coef_, dtype=float)
    assert len(names) == len(coefficients) == 33
    return pipeline, names, coefficients


def numeric_one_sd(train, freq_counts):
    """Return training-set population standard deviations for numeric features."""
    engineered = build_features(train, freq_counts)
    return {
        name: float(engineered[name].std(ddof=0))
        for name in NUMERIC_FEATURES
    }


def dummy_baselines(linear_pipeline):
    """Map every encoded dummy to its categorical column and dropped baseline."""
    encoder = (
        linear_pipeline.named_steps["preprocess"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )
    assert encoder.drop == "first"
    mapping = {}
    for index, column in enumerate(CATEGORICAL_FEATURES):
        categories = [str(value) for value in encoder.categories_[index]]
        baseline = categories[0]
        prefix = f"{column}_"
        for category in categories[1:]:
            mapping[f"{prefix}{category}"] = (column, category, baseline)
    return mapping


def top_coefficient_rows(names, coefficients, stds, baselines):
    """Describe the three largest coefficients by absolute value."""
    order = np.argsort(np.abs(coefficients))[::-1][:3]
    rows = []
    for rank, index in enumerate(order, start=1):
        name = names[index]
        coefficient = float(coefficients[index])
        if name in baselines:
            column, category, baseline = baselines[name]
            meaning = (
                f"Being `{category}` rather than baseline `{baseline}` for "
                f"`{column}` changes the predicted delivery time by "
                f"{coefficient:.6f} minutes, holding other features fixed."
            )
            kind = "one-hot dummy"
            baseline_text = baseline
        else:
            std = stds[name]
            meaning = (
                f"A one-standard-deviation increase in `{name}` "
                f"(1 SD = {std:.6f} units) changes the predicted delivery time "
                f"by {coefficient:.6f} minutes, holding other features fixed."
            )
            kind = "standardised numeric"
            baseline_text = "Not applicable"
        rows.append(
            {
                "rank": rank,
                "feature": name,
                "coefficient": coefficient,
                "abs_coefficient": abs(coefficient),
                "type": kind,
                "baseline": baseline_text,
                "meaning": meaning,
            }
        )
    return rows


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def compare_models(linear_rmse, knn_rows, best_k, best_rmse):
    """Build a short training-only comparison sentence."""
    if best_rmse < linear_rmse:
        winner = f"KNN (k={best_k}) has the lower cross-validated RMSE"
        difference = linear_rmse - best_rmse
    else:
        winner = "Linear Regression has the lower cross-validated RMSE"
        difference = best_rmse - linear_rmse
    direction = "lower"
    return (
        f"Using the same 5-fold protocol on `data/train.csv`, Linear Regression "
        f"achieved a mean CV RMSE of {linear_rmse:.6f} minutes and the best KNN "
        f"(k={best_k}) achieved {best_rmse:.6f} minutes. {winner} by "
        f"{difference:.6f} minutes ({direction} is better). Linear Regression "
        "is simpler and directly interpretable through coefficients; KNN can "
        "capture local structure but is more sensitive to feature scaling and "
        "distance behaviour. No test-set figure was used for this comparison."
    )


def build_report_section(
    results,
    coefficient_rows,
    knn_rows,
    best_k,
    best_rmse,
    comparison,
):
    """Build the Task 3 report section from computed values."""
    coefficient_table = markdown_table(
        [
            "Rank",
            "Feature",
            "Coefficient",
            "Absolute coefficient",
            "Type",
            "Baseline category",
            "Interpretation in delivery-time minutes",
        ],
        [
            (
                row["rank"],
                f"`{row['feature']}`",
                f"{row['coefficient']:.6f}",
                f"{row['abs_coefficient']:.6f}",
                row["type"],
                row["baseline"],
                row["meaning"],
            )
            for row in coefficient_rows
        ],
    )

    knn_table = markdown_table(
        ["k", "Mean CV RMSE (minutes)"],
        [(row["k"], f"{row['rmse']:.6f}") for row in knn_rows],
    )

    verification_table = markdown_table(
        ["Check", "Result"],
        [
            ("Linear Regression fitted successfully", results["linear_fitted"]),
            ("Linear coefficient count", f"{results['coefficient_count']} (expected 33)"),
            ("KNN k values tested", f"{len(knn_rows)} values: {', '.join(str(r['k']) for r in knn_rows)}"),
            ("Folds used per k", results["folds_per_k"]),
            ("KFold n_splits", results["n_splits"]),
            ("KFold shuffle", results["shuffle"]),
            ("KFold random_state", results["random_state"]),
            ("Complete pipeline fitted inside each fold", results["cv_clones_pipeline"]),
            ("Best k chosen only from CV RMSE", results["best_from_cv"]),
            ("Script reads no test data", results["no_test_data"]),
        ],
    )

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 3: linear and distance-based models",
            "",
            "All fitting, cross-validation, coefficients and model selection use only "
            f"`data/train.csv` ({results['train_rows']} rows). No test data was read, "
            "so test information could not influence the model or k choice.",
            "",
            "### Linear Regression methodology",
            "",
            "The model uses the Task 2 `FunctionTransformer(build_features, "
            "kw_args={\"freq_counts\": freq_counts})` as its first step, followed by "
            "the Task 2 preprocessing ColumnTransformer and `LinearRegression()`. "
            "The design was fitted on all training rows for the reported coefficients. "
            "For a like-for-like comparison with KNN, the same complete pipeline was "
            "also evaluated with the same 5-fold shuffled cross-validation protocol "
            "(seed 42) using RMSE. Task 2 already verified that this linear design "
            "matrix plus intercept has full column rank (34).",
            "",
            "### Linear Regression results",
            "",
            f"Mean 5-fold CV RMSE: {results['linear_cv_rmse']:.6f} minutes. "
            f"Training fit RMSE on the 9568 rows used for coefficient estimation: "
            f"{results['linear_train_rmse']:.6f} minutes. Both figures use training "
            "data only.",
            "",
            "### Three largest coefficients by absolute value",
            "",
            coefficient_table,
            "",
            "Numeric predictors were standardised by the pipeline, so their "
            "coefficients describe the change in predicted minutes per one standard "
            "deviation increase, holding other features fixed. For every one-hot "
            "dummy, the coefficient is a difference from the explicitly named "
            "baseline category, not an absolute effect for that category.",
            "",
            "### KNN methodology",
            "",
            "KNN regression used the complete Task 2 pipeline so feature engineering, "
            "imputation, numeric standardisation and one-hot encoding were fitted "
            "inside each of the five cross-validation training folds. Numeric "
            "features were standardised; categorical features were one-hot encoded "
            "without dropping a baseline so no arbitrary category gets privileged "
            "zero-distance status under Euclidean distance. Every odd k from 3 to 31 "
            "inclusive was evaluated with `KFold(n_splits=5, shuffle=True, "
            "random_state=42)`. The scorer returned negative RMSE and the reported "
            "value is its negated mean, i.e. mean RMSE in minutes.",
            "",
            "### k versus mean CV RMSE",
            "",
            knn_table,
            "",
            f"Best k by cross-validation only: **{best_k}**, with mean CV RMSE "
            f"**{best_rmse:.6f} minutes**. The test set was not used to choose k.",
            "",
            "### Linear Regression vs KNN",
            "",
            comparison,
            "",
            "### Task 3 verification",
            "",
            verification_table,
            END_MARKER,
        ]
    )


def write_report(section):
    """Append Task 3 while preserving all earlier report sections."""
    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
        if START_MARKER in report and END_MARKER in report:
            before, remainder = report.split(START_MARKER, 1)
            _, after = remainder.split(END_MARKER, 1)
            updated = before + section + after
        else:
            updated = report.rstrip("\n") + "\n\n" + section + "\n"
    else:
        updated = "# Part B Stage 1: ETA Model\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 3, print every computed number and update the report."""
    train = load_training_only()
    y = train[TARGET].to_numpy(dtype=float)
    freq_counts = frequency_counts(train)
    cv = make_cv()

    linear_pipeline, names, coefficients = fit_linear_and_coefficients(train, freq_counts)
    train_predictions = linear_pipeline.predict(train)
    train_rmse = float(np.sqrt(np.mean((y - train_predictions) ** 2)))

    linear_original = make_linear_pipeline(freq_counts)
    linear_fold_scores = cross_validated_rmse(linear_original, train, y, cv)
    linear_cv_rmse = float(-linear_fold_scores.mean())

    knn_rows = []
    for k in K_VALUES:
        estimator = make_knn_pipeline(freq_counts, k)
        scores = cross_validated_rmse(estimator, train, y, cv)
        knn_rows.append(
            {
                "k": k,
                "fold_scores": scores,
                "rmse": float(-scores.mean()),
            }
        )
        print(f"k={k:2d} mean_cv_rmse={-scores.mean():.6f} "
              f"folds={len(scores)} fold_rmse={np.round(-scores, 6).tolist()}")

    best_row = min(knn_rows, key=lambda row: row["rmse"])
    best_k = int(best_row["k"])
    best_rmse = float(best_row["rmse"])

    stds = numeric_one_sd(train, freq_counts)
    baselines = dummy_baselines(linear_pipeline)
    coefficient_rows = top_coefficient_rows(names, coefficients, stds, baselines)

    script_source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(script_source)
    read_csv_targets = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "read_csv"
        ):
            for argument in node.args:
                if isinstance(argument, ast.Name):
                    read_csv_targets.append(argument.id)
                elif isinstance(argument, ast.Constant):
                    read_csv_targets.append(str(argument.value))

    verification = {
        "linear_fitted": hasattr(linear_pipeline.named_steps["model"], "coef_"),
        "coefficient_count": len(coefficients),
        "folds_per_k": sorted({len(row["fold_scores"]) for row in knn_rows}),
        "n_splits": cv.get_n_splits(),
        "shuffle": cv.shuffle,
        "random_state": cv.random_state,
        "cv_clones_pipeline": (
            not hasattr(linear_original.named_steps["model"], "coef_")
        ),
        "best_from_cv": best_k in K_VALUES and best_rmse == min(
            row["rmse"] for row in knn_rows
        ),
        "no_test_data": all(
            "test" not in target.lower() for target in read_csv_targets
        ),
    }
    assert verification["linear_fitted"]
    assert verification["coefficient_count"] == 33
    assert verification["folds_per_k"] == [N_SPLITS]
    assert verification["n_splits"] == N_SPLITS
    assert verification["shuffle"] is True
    assert verification["random_state"] == SEED
    assert verification["cv_clones_pipeline"]
    assert verification["best_from_cv"]
    assert verification["no_test_data"]

    comparison = compare_models(linear_cv_rmse, knn_rows, best_k, best_rmse)

    results = {
        "train_rows": len(train),
        "linear_cv_rmse": linear_cv_rmse,
        "linear_train_rmse": train_rmse,
        "coefficient_count": len(coefficients),
        **verification,
    }

    print(f"train rows used: {len(train)}")
    print(f"read_csv targets: {read_csv_targets}")
    print(f"linear CV RMSE: {linear_cv_rmse:.6f} minutes")
    print(f"linear full-train fit RMSE: {train_rmse:.6f} minutes")
    print(f"linear coefficient count: {len(coefficients)}")
    for row in coefficient_rows:
        print(
            f"top coefficient {row['rank']}: {row['feature']} = "
            f"{row['coefficient']:.6f} ({row['type']}; baseline={row['baseline']})"
        )
    print(f"best k: {best_k}")
    print(f"best k mean CV RMSE: {best_rmse:.6f} minutes")
    for name, value in verification.items():
        print(f"check {name}: {value}")

    write_report(
        build_report_section(
            results, coefficient_rows, knn_rows, best_k, best_rmse, comparison
        )
    )
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
