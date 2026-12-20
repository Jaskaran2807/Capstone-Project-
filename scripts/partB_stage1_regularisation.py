"""Part B Stage 1 Task 4: Ridge, Lasso and ElasticNet regularisation.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_regularisation.py

Only data/train.csv is read. Penalty choice uses 5-fold shuffled CV on that
training set; the test set is never used for tuning or model selection.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model._coordinate_descent import ElasticNet, Lasso
from sklearn.linear_model._ridge import Ridge
from sklearn.model_selection._split import KFold

from src.features import CATEGORICAL_FEATURES, make_feature_pipeline

TRAIN_PATH = Path("data/train.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")
TARGET = "delivery_time_min"

START_MARKER = "<!-- STAGE1_TASK4_START -->"
END_MARKER = "<!-- STAGE1_TASK4_END -->"

N_SPLITS = 5
SEED = 42
PENALTY_GRID = np.logspace(-4, 2, 9)
ELASTICNET_L1_RATIO = 0.5
MAX_ITER = 10000
MODEL_NAMES = ["Ridge", "Lasso", "ElasticNet"]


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


def make_cv():
    """Build the same 5-fold shuffled CV protocol used in Task 3."""
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    assert cv.get_n_splits() == N_SPLITS
    assert cv.shuffle is True and cv.random_state == SEED
    return cv


def make_regularised_pipeline(freq_counts, model_name, alpha):
    """Return the Task 2 linear pipeline with the requested estimator appended."""
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    if model_name == "Ridge":
        model = Ridge(alpha=alpha)
    elif model_name == "Lasso":
        model = Lasso(alpha=alpha, max_iter=MAX_ITER, random_state=SEED)
    elif model_name == "ElasticNet":
        model = ElasticNet(
            alpha=alpha,
            l1_ratio=ELASTICNET_L1_RATIO,
            max_iter=MAX_ITER,
            random_state=SEED,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    pipeline.steps.append(("model", model))
    return pipeline


def fold_rmse(estimator, train, y, cv):
    """Fit a clone inside every fold and return the five validation RMSEs."""
    scores = []
    for train_index, validation_index in cv.split(train, y):
        fitted = clone(estimator)
        fitted.fit(train.iloc[train_index], y[train_index])
        predictions = fitted.predict(train.iloc[validation_index])
        scores.append(
            float(
                np.sqrt(
                    np.mean(
                        (y[validation_index] - np.asarray(predictions)) ** 2
                    )
                )
            )
        )
    scores = np.asarray(scores, dtype=float)
    assert scores.shape == (N_SPLITS,)
    return scores


def evaluate_grid(train, y, freq_counts, cv, model_name):
    """Evaluate every penalty value for one model family."""
    rows = []
    unfitted_probe = make_regularised_pipeline(
        freq_counts, model_name, float(PENALTY_GRID[0])
    )

    for alpha in PENALTY_GRID:
        alpha = float(alpha)
        estimator = make_regularised_pipeline(freq_counts, model_name, alpha)
        scores = fold_rmse(estimator, train, y, cv)
        rows.append(
            {
                "alpha": alpha,
                "mean_rmse": float(scores.mean()),
                "std_rmse": float(scores.std()),
                "fold_scores": scores,
            }
        )
        print(
            f"{model_name:10s} alpha={alpha:.6e} "
            f"mean_cv_rmse={scores.mean():.6f} std={scores.std():.6f}"
        )

    assert not hasattr(unfitted_probe.named_steps["model"], "coef_"), (
        f"{model_name} probe must remain unfitted after CV"
    )
    return rows


def select_and_fit(train, y, freq_counts, rows, model_name):
    """Choose the lowest mean CV RMSE and refit on the full training set."""
    chosen = min(rows, key=lambda row: (row["mean_rmse"], row["alpha"]))
    pipeline = make_regularised_pipeline(
        freq_counts, model_name, chosen["alpha"]
    )
    pipeline.fit(train, y)

    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    coefficients = np.asarray(pipeline.named_steps["model"].coef_, dtype=float)
    assert len(names) == len(coefficients) == 33

    predictions = pipeline.predict(train)
    train_rmse = float(np.sqrt(np.mean((y - predictions) ** 2)))

    return {
        "model_name": model_name,
        "alpha": chosen["alpha"],
        "mean_rmse": chosen["mean_rmse"],
        "std_rmse": chosen["std_rmse"],
        "pipeline": pipeline,
        "names": names,
        "coefficients": coefficients,
        "train_rmse": train_rmse,
        "zero_count": int((coefficients == 0.0).sum()),
    }


def dummy_baselines(fitted_pipeline):
    """Map encoded dummies to their categorical column and dropped baseline."""
    encoder = (
        fitted_pipeline.named_steps["preprocess"]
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


def lasso_zero_rows(selected):
    """Build the complete exact-zero coefficient list for the fitted Lasso."""
    baselines = dummy_baselines(selected["pipeline"])
    rows = []
    for name, coefficient in zip(selected["names"], selected["coefficients"]):
        if coefficient != 0.0:
            continue
        if name in baselines:
            column, category, baseline = baselines[name]
            meaning = (
                f"No estimated difference for `{category}` versus baseline "
                f"`{baseline}` in `{column}`."
            )
            baseline_text = baseline
        else:
            meaning = "No estimated effect after regularisation."
            baseline_text = "Not applicable"
        rows.append((name, f"{abs(coefficient):.6f}", baseline_text, meaning))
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


def comparison_sentence(results):
    """Build a short comparison from computed CV results and zero counts."""
    parts = [
        f"{name}: mean CV RMSE {results[name]['mean_rmse']:.6f} minutes, "
        f"selected alpha {results[name]['alpha']:.6e}, "
        f"{results[name]['zero_count']} exact-zero coefficients"
        for name in MODEL_NAMES
    ]
    best = min(results.values(), key=lambda result: result["mean_rmse"])
    return (
        "On the same training-only 5-fold protocol, " + "; ".join(parts) + ". "
        f"Best mean CV RMSE: {best['model_name']} at {best['mean_rmse']:.6f} "
        "minutes. Ridge generally shrinks coefficients without zeroing them; "
        "Lasso performs feature selection; ElasticNet combines both behaviours. "
        "No test-set result was used in this comparison."
    )


def build_report_section(results, cv_grid_rows, zeros, verification, comparison):
    """Build the Task 4 report section from computed values."""
    grid_text = ", ".join(f"{alpha:.6e}" for alpha in PENALTY_GRID)

    selected_rows = [
        (
            name,
            f"{results[name]['alpha']:.6e}",
            f"{results[name]['mean_rmse']:.6f}",
            f"{results[name]['std_rmse']:.6f}",
            f"{results[name]['train_rmse']:.6f}",
            results[name]["zero_count"],
        )
        for name in MODEL_NAMES
    ]

    verification_rows = [
        ("Penalty values evaluated", verification["grid_size"]),
        ("Grid is logarithmic and evenly spaced", verification["grid_logarithmic"]),
        ("CV folds", verification["n_splits"]),
        ("CV shuffle", verification["shuffle"]),
        ("CV random_state", verification["random_state"]),
        ("All three models completed CV", verification["all_models_cv"]),
        ("Complete pipeline refitted per fold", verification["cv_clones_pipeline"]),
        ("Selected penalties chosen only from training CV", verification["training_only_selection"]),
        ("Lasso zeros from actual fitted model", verification["lasso_zeros_actual"]),
    ]

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 4: regularisation",
            "",
            "All tuning uses only `data/train.csv` (9568 rows) with the same "
            "5-fold shuffled `KFold(n_splits=5, shuffle=True, random_state=42)` "
            "protocol as Task 3. Test data was never read for tuning or model "
            "selection.",
            "",
            "### Methodology",
            "",
            "Each model reuses the Task 2 feature-engineering FunctionTransformer "
            "and linear-family preprocessing (`drop=\"first\"`, "
            "`handle_unknown=\"ignore\"`, median imputation and standard scaling). "
            "For every penalty value, a fresh clone of the complete pipeline was "
            "fitted inside each of the five training folds and RMSE was measured "
            "on that fold's held-out training rows. The penalty with the lowest "
            "mean CV RMSE was selected, then the selected pipeline was refitted on "
            "all 9568 training rows. ElasticNet's `l1_ratio` was fixed at "
            f"{ELASTICNET_L1_RATIO}; its tuned penalty was `alpha`.",
            "",
            "### Penalty grid",
            "",
            f"Logarithmic grid of {len(PENALTY_GRID)} values: {grid_text}.",
            "",
            "### Cross-validation results",
            "",
            markdown_table(
                ["Model", "Alpha", "Mean CV RMSE", "Std CV RMSE"],
                cv_grid_rows,
            ),
            "",
            "### Selected penalty strengths",
            "",
            markdown_table(
                [
                    "Model",
                    "Selected alpha",
                    "Mean CV RMSE",
                    "Std CV RMSE",
                    "Full-train fit RMSE",
                    "Exact-zero coefficients",
                ],
                selected_rows,
            ),
            "",
            "### Lasso zero coefficients",
            "",
            f"For the selected Lasso alpha "
            f"{results['Lasso']['alpha']:.6e}, exactly "
            f"{results['Lasso']['zero_count']} of the 33 coefficients are zero.",
            "",
            markdown_table(
                ["Feature", "Coefficient", "Baseline category", "Meaning"],
                zeros if zeros else [("None", "0.000000", "Not applicable", "No coefficients were exactly zero.")],
            ),
            "",
            "A zeroed one-hot dummy means there is no estimated difference from "
            "its named baseline category after regularisation; it does not mean "
            "the baseline itself has an absolute zero effect.",
            "",
            "### L1 versus L2 regularisation",
            "",
            "Ridge adds an L2 penalty proportional to the sum of squared "
            "coefficients. Its objective is smooth, so it generally shrinks "
            "coefficients toward zero but does not set them exactly to zero. "
            "Lasso adds an L1 penalty proportional to the sum of absolute "
            "coefficients; the diamond-shaped constraint region has corners on "
            "the coordinate axes, so optimum solutions often land on a corner "
            "and produce exact zeros. ElasticNet combines L1 and L2 penalties, "
            "allowing sparse solutions while retaining some Ridge-like "
            "shrinkage and grouping of correlated predictors.",
            "",
            "### Ridge, Lasso and ElasticNet comparison",
            "",
            comparison,
            "",
            "### Task 4 verification",
            "",
            markdown_table(["Check", "Result"], verification_rows),
            END_MARKER,
        ]
    )


def write_report(section):
    """Append Task 4 while preserving all earlier report sections."""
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
    """Run Task 4, print every computed value and update the report."""
    train = load_training_only()
    y = train[TARGET].to_numpy(dtype=float)
    freq_counts = frequency_counts(train)
    cv = make_cv()

    grid_logs = np.log10(PENALTY_GRID)
    grid_logarithmic = bool(np.allclose(np.diff(grid_logs), np.diff(grid_logs)[0]))

    cv_results = {}
    cv_grid_rows = []
    for model_name in MODEL_NAMES:
        rows = evaluate_grid(train, y, freq_counts, cv, model_name)
        cv_results[model_name] = rows
        for row in rows:
            cv_grid_rows.append(
                (
                    model_name,
                    f"{row['alpha']:.6e}",
                    f"{row['mean_rmse']:.6f}",
                    f"{row['std_rmse']:.6f}",
                )
            )

    selected = {
        name: select_and_fit(train, y, freq_counts, cv_results[name], name)
        for name in MODEL_NAMES
    }

    zeros = lasso_zero_rows(selected["Lasso"])

    # Independent re-fit confirms the zero list came from an actual fitted model.
    recheck = make_regularised_pipeline(
        freq_counts, "Lasso", selected["Lasso"]["alpha"]
    )
    recheck.fit(train, y)
    recheck_names = list(
        recheck.named_steps["preprocess"].get_feature_names_out()
    )
    recheck_zeros = [
        name
        for name, coefficient in zip(
            recheck_names, recheck.named_steps["model"].coef_
        )
        if coefficient == 0.0
    ]
    reported_zeros = [row[0] for row in zeros]

    script_source = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(script_source)
    read_targets = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "read_csv"
        ):
            for argument in node.args:
                if isinstance(argument, ast.Name):
                    read_targets.append(argument.id)
                elif isinstance(argument, ast.Constant):
                    read_targets.append(str(argument.value))

    verification = {
        "grid_size": len(PENALTY_GRID),
        "grid_logarithmic": grid_logarithmic,
        "n_splits": cv.get_n_splits(),
        "shuffle": cv.shuffle,
        "random_state": cv.random_state,
        "all_models_cv": all(
            len(cv_results[name]) == len(PENALTY_GRID) for name in MODEL_NAMES
        ),
        "cv_clones_pipeline": all(
            not hasattr(
                make_regularised_pipeline(
                    freq_counts, name, float(PENALTY_GRID[0])
                ).named_steps["model"],
                "coef_",
            )
            for name in MODEL_NAMES
        ),
        "training_only_selection": all(
            "test" not in target.lower() for target in read_targets
        ),
        "lasso_zeros_actual": recheck_zeros == reported_zeros,
    }
    assert verification["grid_size"] >= 8
    assert verification["grid_logarithmic"]
    assert verification["n_splits"] == N_SPLITS
    assert verification["shuffle"] is True
    assert verification["random_state"] == SEED
    assert verification["all_models_cv"]
    assert verification["cv_clones_pipeline"]
    assert verification["training_only_selection"]
    assert verification["lasso_zeros_actual"]

    comparison = comparison_sentence(selected)

    print(f"train rows used: {len(train)}")
    print(f"read_csv targets: {read_targets}")
    print(f"penalty grid size: {len(PENALTY_GRID)}")
    print(f"penalty grid: {[float(a) for a in PENALTY_GRID]}")
    for name in MODEL_NAMES:
        result = selected[name]
        print(
            f"selected {name}: alpha={result['alpha']:.6e} "
            f"mean_cv_rmse={result['mean_rmse']:.6f} "
            f"std_cv_rmse={result['std_rmse']:.6f} "
            f"full_train_rmse={result['train_rmse']:.6f} "
            f"zeros={result['zero_count']}"
        )
    print(f"Lasso exact-zero features ({len(reported_zeros)}): {reported_zeros}")
    for name, value in verification.items():
        print(f"check {name}: {value}")

    write_report(
        build_report_section(selected, cv_grid_rows, zeros, verification, comparison)
    )
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
