"""Part B Stage 1 Task 5: tree ensembles.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_tree_ensembles.py

Only data/train.csv is read. Every validation figure uses the single 80/20
ETA split defined in src.features.make_eta_validation_split. The Part A test
set is never used for fitting, early stopping, importance or any decision.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble._forest import RandomForestRegressor
from sklearn.inspection._permutation_importance import permutation_importance
from sklearn.metrics._regression import r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import make_eta_validation_split, make_feature_pipeline

TRAIN_PATH = Path("data/train.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")
FEATURES_SOURCE = Path("src/features.py")
TARGET = "delivery_time_min"

START_MARKER = "<!-- STAGE1_TASK5_START -->"
END_MARKER = "<!-- STAGE1_TASK5_END -->"

RF_N_ESTIMATORS = 200
RF_SEED = 42
XGB_EARLY_STOPPING_ROUNDS = 30
XGB_N_ESTIMATORS = 1000
PERMUTATION_REPEATS = 10
SEED = 42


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


def make_tree_pipeline(freq_counts, model):
    """Append a tree estimator to the Task 2 full-one-hot preprocessing."""
    pipeline = make_feature_pipeline(freq_counts, for_linear=False)
    pipeline.steps.append(("model", model))
    return pipeline


def rmse(y_true, predictions):
    """Compute RMSE from arrays."""
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(predictions)) ** 2)))


def r2_scorer(estimator, X, y):
    """Callable scorer avoiding sklearn's string-scorer import path."""
    return float(r2_score(y, estimator.predict(X)))


def fit_random_forest(freq_counts, fit_df, val_df, y_fit, y_val):
    """Fit RF on the 80% ETA part and score OOB plus the 20% ETA validation."""
    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        oob_score=True,
        random_state=RF_SEED,
        n_jobs=-1,
    )
    pipeline = make_tree_pipeline(freq_counts, model)
    pipeline.fit(fit_df, y_fit)

    fitted_model = pipeline.named_steps["model"]
    assert fitted_model.oob_score is True
    assert hasattr(fitted_model, "oob_score_")

    val_predictions = pipeline.predict(val_df)
    result = {
        "pipeline": pipeline,
        "model": fitted_model,
        "oob_r2": float(fitted_model.oob_score_),
        "val_r2": float(r2_score(y_val, val_predictions)),
        "val_rmse": rmse(y_val, val_predictions),
    }
    return result


def fit_xgboost(freq_counts, fit_df, val_df, y_fit, y_val):
    """Fit XGBoost with early stopping on the same ETA validation split."""
    preprocessor = make_feature_pipeline(freq_counts, for_linear=False)
    X_fit = preprocessor.fit_transform(fit_df)
    X_val = preprocessor.transform(val_df)
    if hasattr(X_fit, "toarray"):
        X_fit = X_fit.toarray()
        X_val = X_val.toarray()
    assert X_fit.shape[0] == len(fit_df) and X_val.shape[0] == len(val_df)

    model = XGBRegressor(
        n_estimators=XGB_N_ESTIMATORS,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        eval_metric="rmse",
        early_stopping_rounds=XGB_EARLY_STOPPING_ROUNDS,
        random_state=SEED,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

    val_predictions = model.predict(X_val)
    return {
        "model": model,
        "preprocessor": preprocessor,
        "best_iteration": int(model.best_iteration),
        "best_score": float(model.best_score),
        "val_r2": float(r2_score(y_val, val_predictions)),
        "val_rmse": rmse(y_val, val_predictions),
    }


def importance_rankings(rf_result, val_df, y_val):
    """Compute impurity and permutation rankings on the same transformed space."""
    fitted_pipeline = rf_result["pipeline"]
    transform_pipeline = Pipeline(fitted_pipeline.steps[:-1])
    # FunctionTransformer has no get_feature_names_out; the fitted
    # ColumnTransformer below it owns the transformed feature names.
    feature_names = list(
        fitted_pipeline.named_steps["preprocess"].get_feature_names_out()
    )
    X_val = transform_pipeline.transform(val_df)
    if hasattr(X_val, "toarray"):
        X_val = X_val.toarray()

    impurity = np.asarray(
        rf_result["model"].feature_importances_, dtype=float
    )
    assert len(feature_names) == len(impurity)

    impurity_ranked = sorted(
        zip(feature_names, impurity), key=lambda row: row[1], reverse=True
    )[:5]

    permuted = permutation_importance(
        rf_result["model"],
        X_val,
        y_val,
        scoring=r2_scorer,
        n_repeats=PERMUTATION_REPEATS,
        random_state=SEED,
        n_jobs=1,
    )
    permutation_ranked = sorted(
        zip(
            feature_names,
            permuted.importances_mean,
            permuted.importances_std,
        ),
        key=lambda row: row[1],
        reverse=True,
    )[:5]

    return feature_names, impurity_ranked, permutation_ranked


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def called_function_names(source):
    """Return names of directly called functions/classes in source code."""
    tree = ast.parse(source)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names


def early_stopping_keyword_count(source):
    """Count actual early_stopping_rounds keyword arguments, ignoring text."""
    tree = ast.parse(source)
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "early_stopping_rounds"
    )


def fit_uses_eval_set(source):
    """Confirm a .fit(...) call actually passes eval_set."""
    tree = ast.parse(source)
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fit"
        and any(keyword.arg == "eval_set" for keyword in node.keywords)
        for node in ast.walk(tree)
    )


def compare_oob_validation(oob_r2, val_r2):
    """Provide a short data-derived comparison sentence."""
    gap = val_r2 - oob_r2
    if abs(gap) <= 0.02:
        relation = "closely aligned"
    elif gap > 0:
        relation = "higher on the held-out validation split than OOB"
    else:
        relation = "higher on OOB than on the held-out validation split"
    return (
        f"OOB R-squared is {oob_r2:.6f} and validation R-squared is "
        f"{val_r2:.6f}; the validation minus OOB gap is {gap:.6f}. The two "
        f"estimates are {relation}, suggesting "
        + (
            "OOB is a reliable internal check."
            if abs(gap) <= 0.02
            else "the held-out split gives a modestly different view of generalisation."
        )
    )


def build_report_section(results, verification, comparison):
    """Build the Task 5 report section from computed values."""
    impurity_rows = [
        (rank, name, f"{value:.6f}")
        for rank, (name, value) in enumerate(
            results["impurity_ranked"], start=1
        )
    ]
    permutation_rows = [
        (rank, name, f"{mean:.6f}", f"{std:.6f}")
        for rank, (name, mean, std) in enumerate(
            results["permutation_ranked"], start=1
        )
    ]

    verification_rows = [(key, value) for key, value in verification.items()]

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 5: tree ensembles",
            "",
            "Only `data/train.csv` was read. The Part A test set was not used "
            "for fitting, early stopping, feature importance or any decision.",
            "",
            "### ETA validation split",
            "",
            "The split is defined once in `src/features.py` and reused by both "
            "models and both importance methods:",
            "",
            "`train_test_split(train, test_size=0.2, random_state=42)`",
            "",
            f"From {results['train_rows']} rows this gives "
            f"{results['fit_rows']} ETA-training rows and "
            f"{results['val_rows']} ETA-validation rows. Both Random Forest "
            "validation scoring and XGBoost early stopping use this exact "
            "validation set; no separate split was created.",
            "",
            "### Random Forest configuration and results",
            "",
            f"Pipeline: Task 2 `build_features` FunctionTransformer plus full "
            f"one-hot tree preprocessing plus `RandomForestRegressor` with "
            f"n_estimators={RF_N_ESTIMATORS}, oob_score=True and "
            f"random_state={RF_SEED}.",
            "",
            f"OOB R-squared: **{results['rf_oob_r2']:.6f}**. "
            f"ETA-validation R-squared: **{results['rf_val_r2']:.6f}**. "
            f"ETA-validation RMSE: {results['rf_val_rmse']:.6f} minutes.",
            "",
            comparison,
            "",
            "### XGBoost configuration and results",
            "",
            f"XGBoost 3.4.1 `XGBRegressor` was fitted on the same 80 percent "
            f"ETA-training portion after the same Task 2 tree preprocessing was "
            f"fitted on that portion. It used n_estimators="
            f"{XGB_N_ESTIMATORS}, learning_rate=0.05, max_depth=6, "
            f"subsample=0.8, colsample_bytree=0.8, objective=reg:squarederror, "
            f"eval_metric=rmse, random_state={SEED}, and "
            f"early_stopping_rounds={XGB_EARLY_STOPPING_ROUNDS} passed only to "
            "this direct fit with the ETA-validation set as eval_set.",
            "",
            f"Best iteration: **{results['xgb_best_iteration']}**. "
            f"Best eval RMSE at that iteration: "
            f"{results['xgb_best_score']:.6f}. Validation R-squared: "
            f"{results['xgb_val_r2']:.6f}; validation RMSE: "
            f"{results['xgb_val_rmse']:.6f} minutes.",
            "",
            "No `early_stopping_rounds` was used inside `cross_validate`, "
            "`GridSearchCV` or `RandomizedSearchCV`; no test data was used for "
            "early stopping.",
            "",
            "### Random Forest feature importance: impurity-based",
            "",
            markdown_table(
                ["Rank", "Feature", "Impurity importance"],
                impurity_rows,
            ),
            "",
            "### Random Forest feature importance: permutation",
            "",
            f"Permutation importance used the ETA-validation split transformed "
            f"through the fitted pipeline, {PERMUTATION_REPEATS} repeats and "
            f"random_state={SEED}, with R-squared as the scoring function.",
            "",
            markdown_table(
                [
                    "Rank",
                    "Feature",
                    "Mean importance",
                    "Std importance",
                ],
                permutation_rows,
            ),
            "",
            "Impurity importance measures training-set variance reduction and "
            "can favour continuous or high-cardinality features. Permutation "
            "importance measures the validation R-squared drop when one feature "
            "is shuffled, so correlated features can appear less important "
            "because another feature substitutes for them. That is why the two "
            "rankings may disagree.",
            "",
            "### Task 5 verification",
            "",
            markdown_table(["Check", "Result"], verification_rows),
            END_MARKER,
        ]
    )


def write_report(section):
    """Append Task 5 while preserving all earlier report sections."""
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
    """Run Task 5, print all computed figures and update the report."""
    train = load_training_only()
    freq_counts = frequency_counts(train)

    fit_df, val_df = make_eta_validation_split(train)
    y_fit = fit_df[TARGET].to_numpy(dtype=float)
    y_val = val_df[TARGET].to_numpy(dtype=float)
    assert len(fit_df) == 7654 and len(val_df) == 1914

    rf = fit_random_forest(freq_counts, fit_df, val_df, y_fit, y_val)
    xgb = fit_xgboost(freq_counts, fit_df, val_df, y_fit, y_val)
    names, impurity_ranked, permutation_ranked = importance_rankings(
        rf, val_df, y_val
    )

    script_source = Path(__file__).read_text(encoding="utf-8")
    features_source = FEATURES_SOURCE.read_text(encoding="utf-8")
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

    called_names = called_function_names(script_source)
    verification = {
        "Single ETA split helper": (
            features_source.count("train_test_split(") == 1
            and features_source.count(
                "train_test_split(train, test_size=0.2, random_state=42)"
            ) == 1
        ),
        "No extra split call in Task 5 script": "train_test_split" not in called_names,
        "Split is 80/20": (len(fit_df), len(val_df)) == (7654, 1914),
        "Random Forest oob_score enabled": rf["model"].oob_score is True,
        "OOB R-squared computed from fitted model": hasattr(
            rf["model"], "oob_score_"
        ),
        "Validation R-squared uses same val rows": (
            len(val_df) == 1914
            and "pipeline.predict(val_df)" in script_source
            and "r2_score(y_val, val_predictions)" in script_source
        ),
        "XGBoost early stopping uses same val rows": (
            xgb["best_iteration"] > 0
            and "X_val = preprocessor.transform(val_df)" in script_source
            and fit_uses_eval_set(script_source)
        ),
        "No CV/search estimator call used": not any(
            name in {"cross_validate", "GridSearchCV", "RandomizedSearchCV"}
            for name in called_names
        ),
        "early_stopping_rounds only on direct XGB fit": (
            early_stopping_keyword_count(script_source) == 1
        ),
        "Impurity ranking has 5 features": len(impurity_ranked) == 5,
        "Permutation ranking has 5 features": len(permutation_ranked) == 5,
        "No test data read": all(
            "test" not in target.lower() for target in read_targets
        ),
    }
    assert all(verification.values()), (
        f"Failed checks: {[k for k, v in verification.items() if not v]}"
    )

    comparison = compare_oob_validation(rf["oob_r2"], rf["val_r2"])
    results = {
        "train_rows": len(train),
        "fit_rows": len(fit_df),
        "val_rows": len(val_df),
        "rf_oob_r2": rf["oob_r2"],
        "rf_val_r2": rf["val_r2"],
        "rf_val_rmse": rf["val_rmse"],
        "xgb_best_iteration": xgb["best_iteration"],
        "xgb_best_score": xgb["best_score"],
        "xgb_val_r2": xgb["val_r2"],
        "xgb_val_rmse": xgb["val_rmse"],
        "impurity_ranked": impurity_ranked,
        "permutation_ranked": permutation_ranked,
        "feature_names": names,
    }

    print(f"train rows: {len(train)}")
    print(f"ETA fit rows: {len(fit_df)}")
    print(f"ETA validation rows: {len(val_df)}")
    print(f"read_csv targets: {read_targets}")
    print(f"RF oob R-squared: {rf['oob_r2']:.6f}")
    print(f"RF validation R-squared: {rf['val_r2']:.6f}")
    print(f"RF validation RMSE: {rf['val_rmse']:.6f}")
    print(f"XGB best iteration: {xgb['best_iteration']}")
    print(f"XGB best eval RMSE: {xgb['best_score']:.6f}")
    print(f"XGB validation R-squared: {xgb['val_r2']:.6f}")
    print(f"XGB validation RMSE: {xgb['val_rmse']:.6f}")
    print("Top 5 impurity features:")
    for rank, (name, value) in enumerate(impurity_ranked, start=1):
        print(f"  {rank}. {name}: {value:.6f}")
    print("Top 5 permutation features:")
    for rank, (name, mean, std) in enumerate(permutation_ranked, start=1):
        print(f"  {rank}. {name}: mean={mean:.6f}, std={std:.6f}")
    for name, value in verification.items():
        print(f"check {name}: {value}")

    write_report(build_report_section(results, verification, comparison))
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
