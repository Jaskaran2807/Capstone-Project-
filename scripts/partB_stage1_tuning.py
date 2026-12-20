"""Part B Stage 1 Task 6: validation protocol, tuning and experiment tracking.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_tuning.py

Only data/train.csv is used for searches, validation fits and model selection.
data/test.csv is read once, after the chosen configuration is fixed, and only
to calculate the FINAL row's test metrics.
"""

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.linear_model._ridge import Ridge
from sklearn.model_selection._search import (
    GridSearchCV,
    ParameterGrid,
    RandomizedSearchCV,
)
from sklearn.model_selection._split import KFold
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import make_eta_validation_split, make_feature_pipeline

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")
LOG_PATH = Path("experiments/experiment_log.csv")
FEATURES_SOURCE = Path("src/features.py")
TARGET = "delivery_time_min"

START_MARKER = "<!-- STAGE1_TASK6_START -->"
END_MARKER = "<!-- STAGE1_TASK6_END -->"

SEED = 42
N_SPLITS = 5
RIDGE_ALPHAS = np.logspace(-4, 2, 12)
RANDOM_N_ITER = 20
REQUIRED_COLUMNS = [
    "run_id",
    "model",
    "data_version",
    "params_json",
    "cv_rmse_mean",
    "cv_rmse_std",
    "val_rmse",
    "test_rmse",
    "test_mae",
    "test_r2",
    "notes",
]
TEST_COLUMNS = ["test_rmse", "test_mae", "test_r2"]
TEST_EVALUATION_COUNT = 0


def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def load_training_only():
    """Load only the preserved Part A training split."""
    train = pd.read_csv(TRAIN_PATH)
    assert TARGET in train.columns
    assert len(train) == 9568
    assert train[TARGET].notna().all()
    return train


def load_test_once():
    """Read the held-out test split; called only after selection is complete."""
    global TEST_EVALUATION_COUNT
    TEST_EVALUATION_COUNT += 1
    assert TEST_EVALUATION_COUNT == 1, "Test data must be evaluated exactly once."
    test = pd.read_csv(TEST_PATH)
    assert TARGET in test.columns
    assert len(test) == 2392
    assert test[TARGET].notna().all()
    return test


def make_cv():
    """Return the same shuffled 5-fold protocol used in Tasks 3 and 4."""
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    assert cv.get_n_splits() == N_SPLITS
    assert cv.shuffle is True and cv.random_state == SEED
    return cv


def rmse(y_true, predictions):
    """Compute RMSE in minutes."""
    return float(
        np.sqrt(np.mean((np.asarray(y_true) - np.asarray(predictions)) ** 2))
    )


def rmse_scorer(estimator, X, y):
    """Callable scorer: higher is better, so return negative RMSE."""
    return -rmse(y, estimator.predict(X))


def frequency_counts(train):
    """Reuse the fixed Task 2 training-derived restaurant frequency map."""
    return train["restaurant_id"].value_counts().to_dict()


def make_model_pipeline(freq_counts, model_name, params=None):
    """Build the existing Task 2 pipeline with Ridge or XGBoost appended."""
    for_linear = model_name == "Ridge"
    pipeline = make_feature_pipeline(freq_counts, for_linear=for_linear)
    if model_name == "Ridge":
        model = Ridge()
    elif model_name == "XGBRegressor":
        model = XGBRegressor(
            n_estimators=100,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        )
    else:
        raise ValueError(f"Unknown model family: {model_name}")
    pipeline.steps.append(("model", model))
    if params:
        pipeline.set_params(**params)
    return pipeline


def normalize_value(value):
    """Convert numpy scalars to plain JSON-serialisable Python scalars."""
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


def normalize_params(params):
    """Remove the pipeline prefix and make parameters JSON-safe."""
    return {
        key.replace("model__", ""): normalize_value(value)
        for key, value in params.items()
    }


def params_json(params):
    """Return a deterministic params_json value for the experiment log."""
    return json.dumps(normalize_params(params), sort_keys=True, separators=(",", ":"))


def grid_param_grid():
    """Exhaustive Ridge alpha grid: 12 logarithmically spaced values."""
    return {"model__alpha": [float(alpha) for alpha in RIDGE_ALPHAS]}


def random_param_distributions():
    """XGBoost distributions sampled by RandomizedSearchCV."""
    return {
        "model__n_estimators": randint(100, 501),
        "model__learning_rate": loguniform(0.01, 0.3),
        "model__max_depth": randint(2, 9),
        "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.6, 0.4),
        "model__min_child_weight": randint(1, 11),
        "model__reg_lambda": loguniform(1e-3, 10.0),
    }


def run_grid_search(train, y, freq_counts, cv):
    """Exhaustive GridSearchCV for the Ridge family."""
    grid = grid_param_grid()
    search = GridSearchCV(
        estimator=make_model_pipeline(freq_counts, "Ridge"),
        param_grid=grid,
        scoring=rmse_scorer,
        cv=cv,
        refit=False,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(train, y)

    results = search.cv_results_
    candidates = []
    for index, raw_params in enumerate(results["params"]):
        candidates.append(
            {
                "run_id": f"GRID_{index + 1:02d}",
                "model": "Ridge",
                "raw_params": raw_params,
                "params_json": params_json(raw_params),
                "cv_rmse_mean": float(-results["mean_test_score"][index]),
                "cv_rmse_std": float(results["std_test_score"][index]),
                "notes": f"Exhaustive GridSearchCV Ridge candidate {index + 1}/{len(results['params'])}; training folds only.",
            }
        )
    return search, grid, candidates


def run_random_search(train, y, freq_counts, cv):
    """RandomizedSearchCV for the XGBoost family, 20 sampled configurations."""
    distributions = random_param_distributions()
    search = RandomizedSearchCV(
        estimator=make_model_pipeline(freq_counts, "XGBRegressor"),
        param_distributions=distributions,
        n_iter=RANDOM_N_ITER,
        scoring=rmse_scorer,
        cv=cv,
        refit=False,
        random_state=SEED,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(train, y)

    results = search.cv_results_
    candidates = []
    for index, raw_params in enumerate(results["params"]):
        candidates.append(
            {
                "run_id": f"RAND_{index + 1:02d}",
                "model": "XGBRegressor",
                "raw_params": raw_params,
                "params_json": params_json(raw_params),
                "cv_rmse_mean": float(-results["mean_test_score"][index]),
                "cv_rmse_std": float(results["std_test_score"][index]),
                "notes": f"RandomizedSearchCV XGBoost sample {index + 1}/{len(results['params'])}; no early stopping in CV.",
            }
        )
    return search, distributions, candidates


def evaluate_validation_candidate(candidate, freq_counts, fit_df, val_df, y_val):
    """Fit one candidate on the ETA 80% part and score the ETA 20% part."""
    pipeline = make_model_pipeline(
        freq_counts, candidate["model"], candidate["raw_params"]
    )
    y_fit = fit_df[TARGET].to_numpy(dtype=float)
    pipeline.fit(fit_df, y_fit)
    return rmse(y_val, pipeline.predict(val_df))


def select_candidate(candidates):
    """Select using a transparent 50/50 training-only CV and validation score."""
    for candidate in candidates:
        candidate["selection_score"] = (
            0.5 * candidate["cv_rmse_mean"] + 0.5 * candidate["val_rmse"]
        )
    return min(
        candidates,
        key=lambda candidate: (
            candidate["selection_score"],
            candidate["cv_rmse_mean"],
            candidate["run_id"],
        ),
    )


def task1_success_criteria():
    """Parse Task 1's saved success criterion without touching the test set."""
    report = REPORT_PATH.read_text(encoding="utf-8")
    section = report.split("<!-- STAGE1_TASK1_START -->")[1].split(
        "<!-- STAGE1_TASK1_END -->"
    )[0]
    baseline_match = re.search(
        r"baseline test\s*RMSE of\s*([0-9.]+) minutes", section, flags=re.DOTALL
    )
    required_match = re.search(r"at most\s*([0-9.]+) minutes", section)
    assert baseline_match and required_match
    return float(baseline_match.group(1)), float(required_match.group(1))


def build_experiment_rows(candidates, train_hash, chosen, final_val_rmse, test_metrics):
    """Build the exact 11-column experiment log."""
    rows = []
    for candidate in candidates:
        rows.append(
            {
                "run_id": candidate["run_id"],
                "model": candidate["model"],
                "data_version": train_hash,
                "params_json": candidate["params_json"],
                "cv_rmse_mean": f"{candidate['cv_rmse_mean']:.6f}",
                "cv_rmse_std": f"{candidate['cv_rmse_std']:.6f}",
                "val_rmse": f"{candidate['val_rmse']:.6f}",
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
                "notes": candidate["notes"],
            }
        )

    rows.append(
        {
            "run_id": "FINAL",
            "model": chosen["model"],
            "data_version": train_hash,
            "params_json": chosen["params_json"],
            "cv_rmse_mean": f"{chosen['cv_rmse_mean']:.6f}",
            "cv_rmse_std": f"{chosen['cv_rmse_std']:.6f}",
            "val_rmse": f"{final_val_rmse:.6f}",
            "test_rmse": f"{test_metrics['rmse']:.6f}",
            "test_mae": f"{test_metrics['mae']:.6f}",
            "test_r2": f"{test_metrics['r2']:.6f}",
            "notes": "Chosen by 50/50 training-only CV and ETA validation score; val_rmse comes from the 80% fit before full-training refit; test evaluated once at the end.",
        }
    )
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def write_experiment_log(frame):
    """Write the experiment log with exactly the required columns."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(LOG_PATH, index=False, lineterminator="\n")


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def candidate_rank_rows(candidates):
    """Rank candidates by the training-only selection score."""
    ranked = sorted(candidates, key=lambda c: c["selection_score"])
    return [
        (
            rank,
            candidate["run_id"],
            candidate["model"],
            f"{candidate['cv_rmse_mean']:.6f}",
            f"{candidate['val_rmse']:.6f}",
            f"{candidate['selection_score']:.6f}",
        )
        for rank, candidate in enumerate(ranked, start=1)
    ]


def build_report_section(
    train_hash,
    grid,
    grid_candidates,
    random_distributions,
    random_candidates,
    candidates,
    chosen,
    final_val_rmse,
    full_train_rmse,
    test_metrics,
    baseline_rmse,
    required_rmse,
    verification,
):
    """Build a report section entirely from computed values."""
    grid_rows = [
        (
            candidate["run_id"],
            f"{float(candidate['raw_params']['model__alpha']):.6e}",
            f"{candidate['cv_rmse_mean']:.6f}",
            f"{candidate['cv_rmse_std']:.6f}",
            f"{candidate['val_rmse']:.6f}",
        )
        for candidate in grid_candidates
    ]
    random_rows = [
        (
            candidate["run_id"],
            candidate["params_json"],
            f"{candidate['cv_rmse_mean']:.6f}",
            f"{candidate['cv_rmse_std']:.6f}",
            f"{candidate['val_rmse']:.6f}",
        )
        for candidate in random_candidates
    ]

    best_grid = min(grid_candidates, key=lambda c: (c["cv_rmse_mean"], c["run_id"]))
    best_random = min(
        random_candidates, key=lambda c: (c["cv_rmse_mean"], c["run_id"])
    )
    grid_alpha = ", ".join(f"{alpha:.6e}" for alpha in grid["model__alpha"])
    distribution_text = ", ".join(
        f"`{key.replace('model__', '')}`" for key in random_distributions
    )
    meets_target = test_metrics["rmse"] <= required_rmse
    improvement = 100.0 * (baseline_rmse - test_metrics["rmse"]) / baseline_rmse

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 6: validation protocol, tuning and experiment tracking",
            "",
            "### Validation protocol",
            "",
            "All feature, hyperparameter, model and selection decisions used only "
            "`data/train.csv` (9568 rows). The single ETA split from Task 5 was "
            "reused unchanged via `make_eta_validation_split(train)`: 7654 rows "
            "for the fit and 1914 rows for validation. Hyperparameter selection "
            "used 5-fold shuffled `KFold(n_splits=5, shuffle=True, "
            "random_state=42)` on the full training set. The Part A test set was "
            "read once, after selection, only to calculate the FINAL row below.",
            "",
            "Both searches used the existing Task 2 pipeline with "
            "`build_features` as the first `FunctionTransformer` step. Imputation, "
            "scaling and one-hot encoding stayed inside that pipeline, so those "
            "statistics were refitted inside each CV fold. The fixed Task 2 "
            "training-derived restaurant-frequency map was passed through the "
            "same `FunctionTransformer` as in Tasks 1–5. RMSE was the selection "
            "metric; the custom scorer returned negative RMSE and all tables "
            "below show positive RMSE in minutes.",
            "",
            "### GridSearchCV: exhaustive Ridge grid",
            "",
            f"Exhaustive grid over one parameter with {len(grid['model__alpha'])} "
            f"logarithmically spaced alpha values: {grid_alpha}. Every one of the "
            f"{len(grid_candidates)} combinations was evaluated with the same "
            "5-fold CV. `refit=False` was used so no configuration was fitted on "
            "the full training set before selection.",
            "",
            markdown_table(
                ["Run", "Alpha", "Mean CV RMSE", "Std CV RMSE", "ETA val RMSE"],
                grid_rows,
            ),
            "",
            f"Lowest Ridge CV RMSE: {best_grid['run_id']} with alpha "
            f"{float(best_grid['raw_params']['model__alpha']):.6e} at "
            f"{best_grid['cv_rmse_mean']:.6f} minutes; its ETA validation RMSE "
            f"was {best_grid['val_rmse']:.6f} minutes.",
            "",
            "### RandomizedSearchCV: XGBoost configurations",
            "",
            f"`RandomizedSearchCV` sampled {RANDOM_N_ITER} configurations with "
            f"`random_state={SEED}` from distributions over {distribution_text}. "
            "It used the same shuffled 5-fold CV and `refit=False`. "
            "`early_stopping_rounds` was not used anywhere in this task, so no "
            "cross-validated estimator had an invalid validation set.",
            "",
            markdown_table(
                [
                    "Run",
                    "Parameters",
                    "Mean CV RMSE",
                    "Std CV RMSE",
                    "ETA val RMSE",
                ],
                random_rows,
            ),
            "",
            f"Lowest XGBoost CV RMSE: {best_random['run_id']} at "
            f"{best_random['cv_rmse_mean']:.6f} minutes; its ETA validation RMSE "
            f"was {best_random['val_rmse']:.6f} minutes.",
            "",
            "### Experiment log",
            "",
            f"`experiments/experiment_log.csv` contains {len(candidates) + 1} runs: "
            f"{len(grid_candidates)} exhaustive Ridge runs, {len(random_candidates)} "
            "sampled XGBoost runs and one FINAL row. All rows use the same "
            f"64-character `data_version` SHA-256: `{train_hash}`. Test metric "
            "columns are empty in every candidate row and populated only in FINAL.",
            "",
            "### Model comparison and selection rationale",
            "",
            "Candidates were ranked before any test evaluation by a transparent "
            "50/50 average of mean CV RMSE and ETA validation RMSE, both computed "
            "from training data only. This uses CV to check fold stability and the "
            "held-out ETA split to check generalisation without touching the Part "
            "A test set.",
            "",
            markdown_table(
                [
                    "Rank",
                    "Run",
                    "Model",
                    "Mean CV RMSE",
                    "ETA val RMSE",
                    "Selection score",
                ],
                candidate_rank_rows(candidates),
            ),
            "",
            f"Chosen configuration: **{chosen['run_id']}**, "
            f"**{chosen['model']}**, parameters `{chosen['params_json']}`. "
            f"It had mean CV RMSE {chosen['cv_rmse_mean']:.6f}, CV standard "
            f"deviation {chosen['cv_rmse_std']:.6f} and ETA validation RMSE "
            f"{chosen['val_rmse']:.6f} minutes, giving the lowest training-only "
            f"selection score of {chosen['selection_score']:.6f}. Its validation "
            "RMSE was preserved from the 80% ETA fit before the full-training "
            "refit; the full-training fit RMSE was "
            f"{full_train_rmse:.6f} minutes.",
            "",
            "### Final test evaluation",
            "",
            "The chosen configuration was refitted on all 9568 training rows and "
            "then evaluated once on `data/test.csv`. No test metric entered any "
            "search, comparison, threshold or model choice.",
            "",
            markdown_table(
                ["Metric", "Value"],
                [
                    ("Test RMSE", f"{test_metrics['rmse']:.6f} minutes"),
                    ("Test MAE", f"{test_metrics['mae']:.6f} minutes"),
                    ("Test R-squared", f"{test_metrics['r2']:.6f}"),
                    ("Baseline test RMSE from Task 1", f"{baseline_rmse:.6f} minutes"),
                    ("Maximum RMSE for 30% reduction", f"{required_rmse:.6f} minutes"),
                    ("Observed RMSE reduction", f"{improvement:.6f}%"),
                ],
            ),
            "",
            f"The final model {'meets' if meets_target else 'does not meet'} the "
            f"30 percent RMSE reduction criterion: test RMSE "
            f"{test_metrics['rmse']:.6f} is "
            f"{'at most' if meets_target else 'above'} the Task 1 threshold "
            f"{required_rmse:.6f} minutes. These three test metrics agree exactly "
            "with the FINAL row of `experiments/experiment_log.csv`. The baseline "
            "and Random Forest test figures from Tasks 1 and 5 remain reporting "
            "figures in this report only and were not written to the log.",
            "",
            "### Task 6 verification",
            "",
            markdown_table(
                ["Check", "Result"], [(key, value) for key, value in verification.items()]
            ),
            END_MARKER,
        ]
    )


def write_report(section):
    """Append or replace only the Task 6 marked section."""
    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
        if START_MARKER in report and END_MARKER in report:
            before, remainder = report.split(START_MARKER, 1)
            _, after = remainder.split(END_MARKER, 1)
            updated = before + section + after
        elif report.endswith("\n"):
            # Append directly so the preserved prefix stays byte-for-byte exact.
            updated = report + section + "\n"
        else:
            updated = report + "\n\n" + section + "\n"
    else:
        updated = "# Part B Stage 1: ETA Model\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def called_function_names(source):
    """Return names of directly called functions/classes in source code."""
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names


def call_lines(source, name):
    """Return 1-based line numbers of calls to a named function."""
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


def keyword_count(source, keyword):
    """Count actual keyword arguments named `keyword`."""
    return sum(
        1
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for item in node.keywords
        if item.arg == keyword
    )


def main():
    """Run Task 6, write the log/report and verify all acceptance checks."""
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    prior_before = report_before.split(START_MARKER)[0]

    train = load_training_only()
    y = train[TARGET].to_numpy(dtype=float)
    train_hash = sha256_file(TRAIN_PATH)
    assert len(train_hash) == 64
    freq_counts = frequency_counts(train)
    cv = make_cv()

    fit_df, val_df = make_eta_validation_split(train)
    y_val = val_df[TARGET].to_numpy(dtype=float)
    assert (len(fit_df), len(val_df)) == (7654, 1914)

    grid_search, grid, grid_candidates = run_grid_search(
        train, y, freq_counts, cv
    )
    random_search, random_distributions, random_candidates = run_random_search(
        train, y, freq_counts, cv
    )
    print(
        f"grid search: {len(grid_candidates)} configs, "
        f"best mean CV RMSE {min(c['cv_rmse_mean'] for c in grid_candidates):.6f}"
    )
    print(
        f"random search: {len(random_candidates)} sampled configs, "
        f"best mean CV RMSE {min(c['cv_rmse_mean'] for c in random_candidates):.6f}"
    )
    for candidate in grid_candidates + random_candidates:
        print(
            f"{candidate['run_id']:8s} {candidate['model']:12s} "
            f"cv_mean={candidate['cv_rmse_mean']:.6f} "
            f"cv_std={candidate['cv_rmse_std']:.6f}"
        )

    candidates = grid_candidates + random_candidates
    for candidate in candidates:
        candidate["val_rmse"] = evaluate_validation_candidate(
            candidate, freq_counts, fit_df, val_df, y_val
        )
        print(
            f"{candidate['run_id']:8s} val_rmse={candidate['val_rmse']:.6f}"
        )

    chosen = select_candidate(candidates)
    final_val_rmse_before_refit = chosen["val_rmse"]
    print(
        f"chosen: {chosen['run_id']} {chosen['model']} "
        f"{chosen['params_json']} selection_score={chosen['selection_score']:.6f}"
    )
    print(f"preserved final val RMSE before refit: {final_val_rmse_before_refit:.6f}")

    full_pipeline = make_model_pipeline(
        freq_counts, chosen["model"], chosen["raw_params"]
    )
    full_pipeline.fit(train, y)
    full_predictions = full_pipeline.predict(train)
    full_train_rmse = rmse(y, full_predictions)

    test = load_test_once()
    test_predictions = full_pipeline.predict(test)
    actual = test[TARGET].to_numpy(dtype=float)
    test_metrics = {
        "rmse": rmse(actual, test_predictions),
        "mae": float(np.mean(np.abs(actual - test_predictions))),
        "r2": float(
            1.0
            - np.sum((actual - test_predictions) ** 2)
            / np.sum((actual - actual.mean()) ** 2)
        ),
    }
    assert TEST_EVALUATION_COUNT == 1
    print(
        "final test: "
        f"rmse={test_metrics['rmse']:.6f} "
        f"mae={test_metrics['mae']:.6f} "
        f"r2={test_metrics['r2']:.6f}"
    )

    baseline_rmse, required_rmse = task1_success_criteria()
    experiment_frame = build_experiment_rows(
        candidates, train_hash, chosen, final_val_rmse_before_refit, test_metrics
    )
    write_experiment_log(experiment_frame)

    script_source = Path(__file__).read_text(encoding="utf-8")
    features_source = FEATURES_SOURCE.read_text(encoding="utf-8")
    called = called_function_names(script_source)
    test_call_lines = call_lines(script_source, "load_test_once")
    selection_line = min(call_lines(script_source, "select_candidate"))
    source_lines = script_source.splitlines()

    def first_line(snippet):
        return next(
            index
            for index, line in enumerate(source_lines, start=1)
            if snippet in line
        )

    persisted = pd.read_csv(
        LOG_PATH, dtype=str, keep_default_na=False, na_filter=False
    )
    final_rows = persisted[persisted["run_id"] == "FINAL"]
    non_final = persisted[persisted["run_id"] != "FINAL"]
    grid_expected = [
        tuple(sorted(normalize_params(item).items())) for item in ParameterGrid(grid)
    ]
    grid_actual = [
        tuple(sorted(normalize_params(item["raw_params"]).items()))
        for item in grid_candidates
    ]

    verification = {
        "At least 12 experiment runs": len(persisted) >= 12,
        "Exact required columns": list(persisted.columns) == REQUIRED_COLUMNS,
        "All data_version values are the train SHA-256": (
            all(value == train_hash for value in persisted["data_version"])
            and all(len(value) == 64 for value in persisted["data_version"])
        ),
        "Exactly one FINAL row": len(final_rows) == 1,
        "Non-FINAL test metrics empty": bool(
            (non_final[TEST_COLUMNS] == "").all().all()
        ),
        "FINAL has all three test metrics": bool(
            (final_rows[TEST_COLUMNS] != "").all().all()
        ),
        "FINAL is not baseline or Random Forest": bool(
            not final_rows["model"].str.contains(
                "baseline|forest", case=False, regex=True
            ).any()
        ),
        "Grid search exhausted its defined grid": (
            len(grid_candidates) == len(grid_expected)
            and sorted(grid_actual) == sorted(grid_expected)
        ),
        "Random search sampled at least 20 configurations": (
            RANDOM_N_ITER >= 20
            and len(random_candidates) >= 20
            and random_search.n_iter >= 20
        ),
        "Same ETA split helper reused": (
            features_source.count("train_test_split(") == 1
            and called.count("make_eta_validation_split") == 1
            and called.count("train_test_split") == 0
        ),
        "FINAL val RMSE from chosen 80% fit before full refit": (
            final_rows["val_rmse"].iloc[0]
            == f"{final_val_rmse_before_refit:.6f}"
            and first_line("final_val_rmse_before_refit = chosen")
            < first_line("full_pipeline.fit(train, y)")
        ),
        "Test read and evaluated once after selection": (
            TEST_EVALUATION_COUNT == 1
            and len(test_call_lines) == 1
            and min(test_call_lines) > selection_line
            and called.count("load_test_once") == 1
        ),
        "No early_stopping_rounds in any estimator": keyword_count(
            script_source, "early_stopping_rounds"
        )
        == 0,
        "Tasks 1-5 report prefix intact": prior_before
        == report_before.split(START_MARKER)[0],
    }
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    section = build_report_section(
        train_hash,
        grid,
        grid_candidates,
        random_distributions,
        random_candidates,
        candidates,
        chosen,
        final_val_rmse_before_refit,
        full_train_rmse,
        test_metrics,
        baseline_rmse,
        required_rmse,
        verification,
    )
    write_report(section)
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    assert report_after.split(START_MARKER)[0] == prior_before
    assert report_after.count(START_MARKER) == 1
    assert report_after.count(END_MARKER) == 1

    print(f"train hash: {train_hash}")
    print(f"experiment rows: {len(persisted)}")
    print(f"updated {LOG_PATH}")
    print(f"updated {REPORT_PATH}")
    for key, value in verification.items():
        print(f"check {key}: {value}")


if __name__ == "__main__":
    main()
