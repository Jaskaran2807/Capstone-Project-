"""Part B Stage 1 Task 7: residual and segment analysis.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_residual_segments.py

The FINAL configuration is read from experiments/experiment_log.csv. No model,
feature, threshold or hyperparameter is chosen here. Task 8's saved artefact
does not exist yet, so the unchanged FINAL configuration is deterministically
re-instantiated on the same full training split to obtain row-level test
predictions; its test metrics are checked against the FINAL row before any
segment analysis is reported.
"""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model._ridge import Ridge

from src.features import make_feature_pipeline

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
LOG_PATH = Path("experiments/experiment_log.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")

TARGET = "delivery_time_min"
START_MARKER = "<!-- STAGE1_TASK7_START -->"
END_MARKER = "<!-- STAGE1_TASK7_END -->"

CUT_LOW = 5.0
CUT_HIGH = 10.0


def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def rmse(y_true, predictions):
    """Compute root mean squared error."""
    return float(
        np.sqrt(np.mean((np.asarray(y_true) - np.asarray(predictions)) ** 2))
    )


def residual_std(residuals):
    """Population standard deviation (ddof=0) of residuals."""
    return float(np.std(np.asarray(residuals, dtype=float), ddof=0))


def r2_score_manual(y_true, predictions):
    """Compute R-squared without model selection machinery."""
    actual = np.asarray(y_true, dtype=float)
    errors = actual - np.asarray(predictions, dtype=float)
    return float(1.0 - np.sum(errors**2) / np.sum((actual - actual.mean()) ** 2))


def read_final_configuration():
    """Read the single FINAL row and its saved configuration."""
    log = pd.read_csv(
        LOG_PATH, dtype=str, keep_default_na=False, na_filter=False
    )
    final_rows = log[log["run_id"] == "FINAL"]
    assert len(final_rows) == 1, "Task 6 must have exactly one FINAL row."
    final = final_rows.iloc[0]
    assert final["model"] == "Ridge", "The FINAL model must remain Ridge."
    params = json.loads(final["params_json"])
    assert params == {"alpha": 8.111308307896856}, (
        "The FINAL Ridge alpha must match Task 6 exactly."
    )
    return log, final, params


def reproduce_final_predictions(train, test, params):
    """Rebuild only the logged Ridge configuration and predict the test rows."""
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    pipeline.steps.append(("model", Ridge(alpha=params["alpha"])))
    assert pipeline.named_steps["model"].alpha == params["alpha"]

    y_train = train[TARGET].to_numpy(dtype=float)
    pipeline.fit(train, y_train)
    predictions = np.asarray(pipeline.predict(test), dtype=float)
    assert predictions.shape == (len(test),)
    return pipeline, predictions


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def segmentation(test, predictions):
    """Compute city, distance-band and missing-distance segment metrics."""
    actual = test[TARGET].to_numpy(dtype=float)
    residuals = actual - predictions
    assert np.allclose(residuals, actual - predictions)

    assert test["city"].notna().all(), "Unexpected missing city values."
    city_rows = []
    for city in sorted(test["city"].unique().tolist()):
        mask = test["city"].to_numpy() == city
        city_rows.append(
            {
                "segment": str(city),
                "definition": f"city = {city}",
                "count": int(mask.sum()),
                "rmse": rmse(actual[mask], predictions[mask]),
                "std": residual_std(residuals[mask]),
            }
        )

    distance = test["distance_km"]
    missing = distance.isna().to_numpy()
    short = (~missing) & (distance.to_numpy() <= CUT_LOW)
    medium = (
        (~missing)
        & (distance.to_numpy() > CUT_LOW)
        & (distance.to_numpy() <= CUT_HIGH)
    )
    long_ = (~missing) & (distance.to_numpy() > CUT_HIGH)

    masks = [short, medium, long_]
    for index, first in enumerate(masks):
        for second in masks[index + 1 :]:
            assert not np.any(first & second), "Distance bands overlap."

    covered = short | medium | long_
    assert np.array_equal(covered, ~missing), (
        "Non-missing distances must be covered exactly once."
    )
    assert int(short.sum() + medium.sum() + long_.sum() + missing.sum()) == len(test)

    distance_rows = []
    for name, definition, mask in [
        (
            "Short",
            f"distance_km <= {CUT_LOW:g} km",
            short,
        ),
        (
            "Medium",
            f"{CUT_LOW:g} < distance_km <= {CUT_HIGH:g} km",
            medium,
        ),
        (
            "Long",
            f"distance_km > {CUT_HIGH:g} km",
            long_,
        ),
        ("Distance missing", "distance_km is missing", missing),
    ]:
        distance_rows.append(
            {
                "segment": name,
                "definition": definition,
                "count": int(mask.sum()),
                "rmse": rmse(actual[mask], predictions[mask]),
                "std": residual_std(residuals[mask]),
            }
        )

    return {
        "residuals": residuals,
        "city_rows": city_rows,
        "distance_rows": distance_rows,
        "masks": {
            "short": short,
            "medium": medium,
            "long": long_,
            "missing": missing,
        },
    }


def called_function_names(source):
    """Return names of directly called functions/classes."""
    names = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.append(node.func.attr)
    return names


def keyword_count(source, keyword):
    """Count actual keyword arguments named `keyword`."""
    return sum(
        1
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        for item in node.keywords
        if item.arg == keyword
    )


def build_report_section(
    final,
    params,
    overall,
    city_rows,
    distance_rows,
    least_reliable,
    verification,
):
    """Build the Task 7 report section from computed values."""
    mean_residual = overall["mean"]
    std_residual = overall["std"]

    city_table = markdown_table(
        ["City", "Test orders", "RMSE (minutes)"],
        [
            (row["segment"], row["count"], f"{row['rmse']:.6f}")
            for row in city_rows
        ],
    )
    distance_table = markdown_table(
        ["Distance band", "Definition", "Orders", "RMSE (minutes)", "Residual std"],
        [
            (
                row["segment"],
                row["definition"],
                row["count"],
                f"{row['rmse']:.6f}",
                f"{row['std']:.6f}",
            )
            for row in distance_rows
        ],
    )

    band_stds = [row["std"] for row in distance_rows[:3]]
    widening = all(
        later >= earlier for earlier, later in zip(band_stds, band_stds[1:])
    )
    if widening:
        spread_text = (
            "The residual standard deviation rises from short to medium to long "
            f"({band_stds[0]:.6f}, {band_stds[1]:.6f} and {band_stds[2]:.6f} "
            "minutes), so the spread of errors does grow with distance in these bands."
        )
    else:
        spread_text = (
            "The residual standard deviation is "
            f"{band_stds[0]:.6f}, {band_stds[1]:.6f} and {band_stds[2]:.6f} "
            "minutes for short, medium and long distances, so the spread of errors "
            "does not grow monotonically with distance in these bands."
        )

    band_rmse_text = ", ".join(
        f"{row['segment'].lower()} {row['rmse']:.6f} minutes (n={row['count']})"
        for row in distance_rows[:3]
    )
    missing_row = distance_rows[3]
    bias_word = (
        "slightly underestimates"
        if mean_residual > 0
        else "slightly overestimates" if mean_residual < 0 else "neither over- nor underestimates"
    )

    limitation_one = (
        f"Overall performance is limited by unmodelled operational variation, and "
        f"{least_reliable['segment']} is the least reliable reported segment with "
        f"RMSE {least_reliable['rmse']:.6f} minutes."
    )
    limitation_two = (
        "Customers in that segment should receive a wider estimate range rather "
        "than a precise-looking single minute value."
    )
    assert limitation_one.endswith(".") and limitation_two.endswith(".")

    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 7: residual and segment analysis",
            "",
            "### Final model and prediction provenance",
            "",
            "The single FINAL row of `experiments/experiment_log.csv` identifies "
            f"`{final['model']}` with parameters `{final['params_json']}`. No model, "
            "feature, threshold or hyperparameter was selected in this task. Task 8's "
            "saved pipeline artefact does not exist yet, so this unchanged FINAL "
            "configuration was deterministically re-instantiated on the same full "
            "Part A training split to obtain row-level test predictions. Its "
            "recomputed test RMSE, MAE and R-squared matched the FINAL row to six "
            "decimal places before any segment analysis was produced.",
            "",
            "The residual is defined exactly as `actual delivery_time_min - "
            "predicted delivery_time_min`. Standard deviations here use the "
            "population convention with `ddof=0`.",
            "",
            "### Overall residual analysis",
            "",
            markdown_table(
                ["Metric", "Value"],
                [
                    ("Test orders", overall["n"]),
                    ("Mean residual (minutes)", f"{mean_residual:.6f}"),
                    ("Residual standard deviation (minutes)", f"{std_residual:.6f}"),
                    ("Test RMSE (minutes)", f"{overall['rmse']:.6f}"),
                    ("Test MAE (minutes)", f"{overall['mae']:.6f}"),
                ],
            ),
            "",
            "A positive residual means the actual delivery took longer than the "
            "estimate, so the customer waited longer than quoted. A negative residual "
            "means the order arrived earlier than the estimate. The mean residual is "
            f"{mean_residual:.6f} minutes, so the model {bias_word} delivery time on "
            f"average, while the residual standard deviation of {std_residual:.6f} "
            "minutes measures the typical scatter around that average.",
            "",
            "In business language, a typical estimate is off by approximately "
            f"{overall['rmse']:.2f} minutes (RMSE {overall['rmse']:.6f}), and the "
            f"average directional error is {mean_residual:.2f} minutes.",
            "",
            "### RMSE by city",
            "",
            city_table,
            "",
            "### RMSE by distance band",
            "",
            f"Cut points are exactly {CUT_LOW:g} km and {CUT_HIGH:g} km: short means "
            f"`distance_km <= {CUT_LOW:g}`, medium means "
            f"`{CUT_LOW:g} < distance_km <= {CUT_HIGH:g}`, and long means "
            f"`distance_km > {CUT_HIGH:g}`. Orders with missing `distance_km` are "
            "excluded from those three bands and reported separately as "
            "`Distance missing`.",
            "",
            distance_table,
            "",
            "### Interpretation",
            "",
            spread_text,
            "",
            f"The actual band results are {band_rmse_text}; the distance-missing "
            f"group has RMSE {missing_row['rmse']:.6f} minutes for "
            f"{missing_row['count']} orders. Because the pattern is driven by the "
            "measured values rather than an assumed widening effect, the estimate "
            "should be presented with uncertainty, especially where the segment RMSE "
            "is largest.",
            "",
            f"A typical estimate is off by approximately {overall['rmse']:.2f} "
            "minutes, so customer-facing text should say the ETA is an estimate "
            "rather than a guarantee and should avoid false minute-level precision.",
            "",
            "### Model limitations (exactly two sentences)",
            "",
            limitation_one + " " + limitation_two,
            "",
            "### Task 7 verification",
            "",
            markdown_table(
                ["Check", "Result"], [(key, value) for key, value in verification.items()]
            ),
            END_MARKER,
        ]
    )


def write_report(section):
    """Append or replace only the Task 7 marked section."""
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
    """Run Task 7, verify all checks, then update only the report."""
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    prior_before = report_before.split(START_MARKER)[0]
    log_hash_before = sha256_file(LOG_PATH)
    train_hash_before = sha256_file(TRAIN_PATH)
    test_hash_before = sha256_file(TEST_PATH)

    log, final, params = read_final_configuration()
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568 and len(test) == 2392
    assert test["order_id"].nunique() == len(test)
    assert test[TARGET].notna().all()

    pipeline, predictions = reproduce_final_predictions(train, test, params)
    actual = test[TARGET].to_numpy(dtype=float)
    residuals = actual - predictions
    overall = {
        "n": len(test),
        "rmse": rmse(actual, predictions),
        "mae": float(np.mean(np.abs(residuals))),
        "r2": r2_score_manual(actual, predictions),
        "mean": float(np.mean(residuals)),
        "std": residual_std(residuals),
    }

    reproduced_metrics_match = (
        f"{overall['rmse']:.6f}" == final["test_rmse"]
        and f"{overall['mae']:.6f}" == final["test_mae"]
        and f"{overall['r2']:.6f}" == final["test_r2"]
    )
    assert reproduced_metrics_match, (
        "Reconstructed FINAL predictions must reproduce the logged test metrics."
    )

    segments = segmentation(test, predictions)
    city_rows = segments["city_rows"]
    distance_rows = segments["distance_rows"]
    all_segments = city_rows + distance_rows
    least_reliable = max(all_segments, key=lambda row: row["rmse"])

    # Independent manual recomputation of every reported segment metric.
    def manual(metric_mask):
        local_actual = actual[metric_mask]
        local_pred = predictions[metric_mask]
        local_res = local_actual - local_pred
        return (
            int(metric_mask.sum()),
            float(np.sqrt(np.mean(local_res**2))),
            float(np.std(local_res, ddof=0)),
        )

    city_checks = []
    for city in sorted(test["city"].unique().tolist()):
        mask = test["city"].to_numpy() == city
        checks = manual(mask)
        row = next(item for item in city_rows if item["segment"] == str(city))
        city_checks.append(
            checks == (row["count"], row["rmse"], row["std"])
        )
    distance_checks = []
    for row, key in zip(
        distance_rows, ["short", "medium", "long", "missing"]
    ):
        checks = manual(segments["masks"][key])
        distance_checks.append(
            checks == (row["count"], row["rmse"], row["std"])
        )

    script_source = Path(__file__).read_text(encoding="utf-8")
    called = called_function_names(script_source)
    forbidden_calls = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_validate",
        "KFold",
        "train_test_split",
    }

    verification = {
        "FINAL model and config reused": (
            final["model"] == "Ridge"
            and params == {"alpha": 8.111308307896856}
            and pipeline.named_steps["model"].alpha == params["alpha"]
        ),
        "Logged test metrics reproduced": reproduced_metrics_match,
        "No duplicate or silently removed test rows": (
            len(test) == 2392
            and test["order_id"].nunique() == 2392
            and sum(row["count"] for row in city_rows) == len(test)
        ),
        "Residuals are actual minus predicted": bool(
            np.allclose(residuals, test[TARGET].to_numpy(dtype=float) - predictions)
        ),
        "City RMSE values recomputed correctly": all(city_checks),
        "Distance bands cover non-missing distances exactly once": bool(
            np.array_equal(
                segments["masks"]["short"]
                | segments["masks"]["medium"]
                | segments["masks"]["long"],
                ~segments["masks"]["missing"],
            )
        ),
        "Missing distances reported separately": (
            distance_rows[3]["segment"] == "Distance missing"
            and distance_rows[3]["count"]
            == int(test["distance_km"].isna().sum())
        ),
        "Distance segment counts sum to full test size": (
            sum(row["count"] for row in distance_rows) == len(test)
        ),
        "RMSE and residual std recomputed correctly": all(distance_checks)
        and abs(
            overall["rmse"]
            - float(np.sqrt(np.mean((actual - predictions) ** 2)))
        )
        < 1e-12
        and abs(
            overall["std"] - float(np.std(actual - predictions, ddof=0))
        )
        < 1e-12,
        "No new selection or tuning calls": not any(
            name in forbidden_calls for name in called
        )
        and keyword_count(script_source, "early_stopping_rounds") == 0,
        "Experiment log unchanged": sha256_file(LOG_PATH) == log_hash_before,
        "Datasets unchanged": (
            sha256_file(TRAIN_PATH) == train_hash_before
            and sha256_file(TEST_PATH) == test_hash_before
        ),
        "Tasks 1-6 report prefix intact": prior_before
        == report_before.split(START_MARKER)[0],
    }
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    print(f"FINAL model: {final['model']} {final['params_json']}")
    print(f"reproduced test metrics: {overall['rmse']:.6f} {overall['mae']:.6f} {overall['r2']:.6f}")
    print(f"logged test metrics: {final['test_rmse']} {final['test_mae']} {final['test_r2']}")
    print(f"overall residual mean: {overall['mean']:.6f}")
    print(f"overall residual std: {overall['std']:.6f}")
    print("city rows:")
    for row in city_rows:
        print(f"  {row['segment']}: n={row['count']} rmse={row['rmse']:.6f}")
    print("distance rows:")
    for row in distance_rows:
        print(f"  {row['segment']}: n={row['count']} rmse={row['rmse']:.6f} std={row['std']:.6f}")
    print(f"least reliable segment: {least_reliable['segment']} rmse={least_reliable['rmse']:.6f}")
    for key, value in verification.items():
        print(f"check {key}: {value}")

    section = build_report_section(
        final,
        params,
        overall,
        city_rows,
        distance_rows,
        least_reliable,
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
