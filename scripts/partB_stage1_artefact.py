"""Part B Stage 1 Task 8: save and verify the final pipeline artefact.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_artefact.py

The selected configuration is read from the single FINAL row of
experiments/experiment_log.csv. No model selection or tuning occurs here.
"""

import ast
import hashlib
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model._ridge import Ridge
from sklearn.pipeline import Pipeline

from src.features import (
    FINAL_FEATURE_COLUMNS,
    build_features,
    make_feature_pipeline,
)

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
LOG_PATH = Path("experiments/experiment_log.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")
MODEL_PATH = Path("models/eta_pipeline.joblib")

TARGET = "delivery_time_min"
START_MARKER = "<!-- STAGE1_TASK8_START -->"
END_MARKER = "<!-- STAGE1_TASK8_END -->"
MAX_BYTES = 25 * 1024 * 1024
N_SAMPLE_ROWS = 5


def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def read_final_configuration():
    """Read the unchanged FINAL row from the experiment log."""
    log = pd.read_csv(
        LOG_PATH, dtype=str, keep_default_na=False, na_filter=False
    )
    final_rows = log[log["run_id"] == "FINAL"]
    assert len(final_rows) == 1
    final = final_rows.iloc[0]
    assert final["model"] == "Ridge", "The FINAL model must remain Ridge."
    params = json.loads(final["params_json"])
    assert params == {"alpha": 8.111308307896856}, (
        "The FINAL Ridge alpha must match Task 6 exactly."
    )
    return log, final, params


def build_final_pipeline(train, params):
    """Fit only the logged FINAL Ridge configuration on the full training set."""
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    pipeline.steps.append(("model", Ridge(alpha=params["alpha"])))
    pipeline.fit(train, train[TARGET].to_numpy(dtype=float))
    return pipeline, freq_counts


def task1_success_criteria(report):
    """Parse Task 1's saved baseline and success threshold."""
    section = report.split("<!-- STAGE1_TASK1_START -->")[1].split(
        "<!-- STAGE1_TASK1_END -->"
    )[0]
    baseline = float(
        re.search(
            r"baseline test\s*RMSE of\s*([0-9.]+) minutes",
            section,
            flags=re.DOTALL,
        ).group(1)
    )
    required = float(
        re.search(r"at most\s*([0-9.]+) minutes", section).group(1)
    )
    return baseline, required


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def verify_pipeline_structure(pipeline, freq_counts, params):
    """Check feature, preprocessing and estimator structure before saving."""
    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == [
        "features",
        "preprocess",
        "model",
    ]
    feature_step = pipeline.named_steps["features"]
    assert feature_step.func.__name__ == "build_features"
    assert feature_step.kw_args["freq_counts"] == freq_counts

    preprocessor = pipeline.named_steps["preprocess"]
    assert "num" in preprocessor.named_transformers_
    assert "cat" in preprocessor.named_transformers_
    encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    assert encoder.drop == "first"
    assert encoder.handle_unknown == "ignore"

    model = pipeline.named_steps["model"]
    assert isinstance(model, Ridge)
    assert model.alpha == params["alpha"]
    assert hasattr(model, "coef_")

    sample_frame = pd.DataFrame(
        {
            "order_id": ["check"],
            "customer_id": ["check"],
            "restaurant_id": [next(iter(freq_counts))],
            "order_ts": ["2026-01-01 12:00:00"],
            "city": ["Mumbai"],
            "items": [2],
            "order_value_inr": [100.0],
            "distance_km": [3.0],
            "weather": ["clear"],
            "payment_mode": ["UPI"],
            "promo_used": [0],
        }
    )
    engineered = build_features(sample_frame, freq_counts)
    assert list(engineered.columns) == FINAL_FEATURE_COLUMNS


def build_report_section(
    final,
    params,
    artefact_size_bytes,
    artefact_size_mb,
    artefact_hash,
    sample_rows,
    sample_predictions,
    in_memory_predictions,
    baseline_rmse,
    required_rmse,
    verification,
):
    """Build the Task 8 report section from computed values."""
    selected_test_rmse = float(final["test_rmse"])
    improvement = 100.0 * (baseline_rmse - selected_test_rmse) / baseline_rmse
    meets_target = selected_test_rmse <= required_rmse

    sample_table = markdown_table(
        ["Test row", "order_id", "Predicted delivery time (minutes)"],
        [
            (index, order_id, f"{prediction:.6f}")
            for index, (order_id, prediction) in enumerate(
                zip(sample_rows, sample_predictions), start=1
            )
        ],
    )

    reload_rows = [
        ("Artefact path", MODEL_PATH.as_posix()),
        ("File size", f"{artefact_size_mb!r} MB ({artefact_size_bytes} bytes)"),
        ("SHA-256", artefact_hash),
        ("Reload succeeded", verification["Reloaded pipeline loads successfully"]),
        ("Prediction shape", str(sample_predictions.shape)),
        (
            "Predictions finite",
            verification["Five predictions are finite with shape (5,)"],
        ),
        (
            "Feature-engineering step",
            "FunctionTransformer(build_features, kw_args={'freq_counts': ...})",
        ),
        ("Preprocessing step", "ColumnTransformer with drop='first' one-hot encoding"),
        ("Selected estimator", f"Ridge(alpha={params['alpha']})"),
        (
            "Frequency dictionary preserved",
            verification["Training frequency dictionary survives serialization"],
        ),
        (
            "Reload predictions match in-memory pipeline",
            bool(np.allclose(sample_predictions, in_memory_predictions)),
        ),
    ]

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 8: final artefact",
            "",
            "### Final selected model",
            "",
            f"The single FINAL row of `experiments/experiment_log.csv` selects "
            f"`{final['model']}` with parameters `{final['params_json']}`. This is "
            "the unchanged Task 6 configuration. It was refitted on all 9568 rows "
            "of `data/train.csv`; the test set was not used for fitting.",
            "",
            "### Saved artefact",
            "",
            markdown_table(["Property", "Value"], reload_rows),
            "",
            "The complete pipeline includes `build_features` as the first step "
            "through `FunctionTransformer(..., kw_args={'freq_counts': ...})`, the "
            "Task 2 fitted preprocessing, and the selected Ridge estimator. The "
            "embedded restaurant-frequency dictionary is the same dictionary "
            "computed from the training split in Tasks 2-7.",
            "",
            "### Reload and prediction verification",
            "",
            f"Reloading `{MODEL_PATH.as_posix()}` succeeded and predicting the first "
            f"{N_SAMPLE_ROWS} rows of `data/test.csv` produced the following values:",
            "",
            sample_table,
            "",
            "All five predictions were finite, had shape `(5,)`, and matched the "
            "in-memory pipeline's predictions. The reloaded pipeline still contained "
            "the feature-engineering step, preprocessing step and Ridge estimator, "
            "and its embedded training frequency dictionary compared equal to the "
            "dictionary used during fitting.",
            "",
            "### Security warning",
            "",
            "A model file must never be loaded from an untrusted source: joblib and "
            "pickle deserialization can execute arbitrary malicious code.",
            "",
            "### Final Stage 1 success criterion",
            "",
            f"From the FINAL experiment-log row, test RMSE is "
            f"{selected_test_rmse:.6f} minutes. Task 1's baseline was "
            f"{baseline_rmse:.6f} minutes and the maximum RMSE for a 30 percent "
            f"reduction was {required_rmse:.6f} minutes. The final model "
            f"{'meets' if meets_target else 'does not meet'} the criterion, with an "
            f"observed reduction of {improvement:.6f} percent.",
            "",
            "### Task 8 verification",
            "",
            markdown_table(
                ["Check", "Result"], [(key, value) for key, value in verification.items()]
            ),
            END_MARKER,
        ]
    )


def write_report(section):
    """Append or replace only the Task 8 marked section."""
    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
        if START_MARKER in report and END_MARKER in report:
            before, remainder = report.split(START_MARKER, 1)
            _, after = remainder.split(END_MARKER, 1)
            updated = before + section + after
        elif report.endswith("\n"):
            updated = report + section + "\n"
        else:
            updated = report + "\n\n" + section + "\n"
    else:
        updated = "# Part B Stage 1: ETA Model\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Save, hash, reload, verify and document the final pipeline."""
    protected = [
        "data/generate_data.py",
        "data/orders.csv",
        "data/restaurants.csv",
        "data/customers.csv",
        "data/anomaly_truth.csv",
        "data/interactions.csv",
        "data/tickets.csv",
        "data/help_center.json",
        "data/golden_set.json",
        TRAIN_PATH,
        TEST_PATH,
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
        "reports/partA_data_audit.md",
        "reports/partA_delivery_by_city_weather.csv",
        "reports/partA_late_orders_by_city.csv",
        LOG_PATH,
        ".gitignore",
        "requirements.txt",
    ]
    protected_hashes = {path: sha256_file(path) for path in protected}

    report_before = REPORT_PATH.read_text(encoding="utf-8")
    prior_before = report_before.split(START_MARKER)[0]

    previous_markers = [
        marker
        for task in range(1, 8)
        for marker in (
            f"<!-- STAGE1_TASK{task}_START -->",
            f"<!-- STAGE1_TASK{task}_END -->",
        )
    ]
    assert all(report_before.count(marker) == 1 for marker in previous_markers)
    assert "5.967371" in report_before
    assert "11.394315" in report_before
    print("previous Stage 1 sections and key results verified")

    _, final, params = read_final_configuration()
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568 and len(test) == 2392
    assert sha256_file(TRAIN_PATH) == final["data_version"]

    pipeline, freq_counts = build_final_pipeline(train, params)
    verify_pipeline_structure(pipeline, freq_counts, params)

    sample = test.head(N_SAMPLE_ROWS).copy()
    in_memory_predictions = np.asarray(pipeline.predict(sample), dtype=float)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH, compress=3)

    artefact_size_bytes = MODEL_PATH.stat().st_size
    artefact_size_mb = artefact_size_bytes / (1024 * 1024)
    artefact_hash = sha256_file(MODEL_PATH)
    print(f"artefact path: {MODEL_PATH.as_posix()}")
    print(f"file size bytes: {artefact_size_bytes}")
    print(f"file size MB: {artefact_size_mb!r}")
    print(f"sha256: {artefact_hash}")

    loaded = joblib.load(MODEL_PATH)
    verify_pipeline_structure(loaded, freq_counts, params)
    sample_predictions = np.asarray(loaded.predict(sample), dtype=float)

    assert sample_predictions.shape == (N_SAMPLE_ROWS,)
    assert np.isfinite(sample_predictions).all()
    assert np.allclose(sample_predictions, in_memory_predictions)

    baseline_rmse, required_rmse = task1_success_criteria(report_before)

    script_source = Path(__file__).read_text(encoding="utf-8")
    called = []
    for node in ast.walk(ast.parse(script_source)):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called.append(node.func.attr)
    forbidden_calls = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_validate",
        "KFold",
        "train_test_split",
    }

    verification = {
        "Artefact exists": MODEL_PATH.exists(),
        "File size below 25 MB": artefact_size_bytes < MAX_BYTES,
        "SHA-256 matches saved file": sha256_file(MODEL_PATH) == artefact_hash,
        "Reloaded pipeline loads successfully": isinstance(loaded, Pipeline),
        "Five predictions are finite with shape (5,)": (
            sample_predictions.shape == (N_SAMPLE_ROWS,)
            and bool(np.isfinite(sample_predictions).all())
        ),
        "Pipeline contains feature engineering, preprocessing and Ridge": [
            name for name, _ in loaded.steps
        ]
        == ["features", "preprocess", "model"]
        and loaded.named_steps["features"].func.__name__ == "build_features"
        and loaded.named_steps["model"].alpha == params["alpha"],
        "Training frequency dictionary survives serialization": (
            loaded.named_steps["features"].kw_args["freq_counts"] == freq_counts
        ),
        "Reload predictions match in-memory fit": bool(
            np.allclose(sample_predictions, in_memory_predictions)
        ),
        "FINAL log row unchanged": read_final_configuration()[1].equals(final),
        "No Part A files or datasets modified": all(
            sha256_file(path) == expected
            for path, expected in protected_hashes.items()
        ),
        "Tasks 1-7 report prefix intact": prior_before
        == report_before.split(START_MARKER)[0],
        "No new model selection or tuning calls": not any(
            name in forbidden_calls for name in called
        ),
    }
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    sample_rows = sample["order_id"].tolist()
    for order_id, prediction in zip(sample_rows, sample_predictions):
        print(f"sample prediction order_id={order_id}: {prediction:.6f} minutes")
    for key, value in verification.items():
        print(f"check {key}: {value}")

    section = build_report_section(
        final,
        params,
        artefact_size_bytes,
        artefact_size_mb,
        artefact_hash,
        sample_rows,
        sample_predictions,
        in_memory_predictions,
        baseline_rmse,
        required_rmse,
        verification,
    )
    write_report(section)
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    assert report_after.split(START_MARKER)[0] == prior_before
    assert report_after.count(START_MARKER) == 1
    assert report_after.count(END_MARKER) == 1
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
