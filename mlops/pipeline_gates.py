"""Part E Task 3 release gates for the saved Part B models."""

import argparse
import json
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import FINAL_FEATURE_COLUMNS, build_features

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
ETA_MODEL_PATH = Path("models/eta_pipeline.joblib")
CANCEL_MODEL_PATH = Path("models/cancel_pipeline.joblib")
EXPECTED_FEATURE_COUNT = len(FINAL_FEATURE_COLUMNS)
MINORITY_SHARE_THRESHOLD = 0.05


def result(passed, reasons, metrics=None):
    """Return the common gate result structure."""
    return {
        "passed": bool(passed),
        "reasons": list(reasons),
        "metrics": metrics or {},
    }


def data_quality_gate(train_path=TRAIN_PATH):
    """Check training data quality after the saved pipeline's imputation."""
    train = pd.read_csv(train_path)
    cancelled = train["cancelled"]
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    engineered = build_features(train, freq_counts)
    reasons = []
    metrics = {
        "rows": len(train),
        "engineered_feature_count": len(engineered.columns),
        "minority_share": float(cancelled.mean()),
    }
    eta = joblib.load(ETA_MODEL_PATH)
    transformed = eta.named_steps["preprocess"].transform(engineered)
    metrics["transformed_feature_count"] = int(transformed.shape[1])
    checks = {
        "no_missing_after_imputation": not np.isnan(np.asarray(transformed)).any(),
        "exact_expected_feature_count": len(engineered.columns)
        == EXPECTED_FEATURE_COUNT,
        "binary_cancelled_target": set(cancelled.dropna().unique()).issubset({0, 1}),
        "no_constant_feature": all(
            engineered[column].nunique(dropna=False) > 1
            for column in engineered.columns
        ),
        "minority_share_at_least_5_percent": (
            min(cancelled.mean(), 1 - cancelled.mean())
            >= MINORITY_SHARE_THRESHOLD
        ),
    }
    for name, passed in checks.items():
        if not passed:
            reasons.append(name)
    metrics["checks"] = {
        name: bool(passed) for name, passed in checks.items()
    }
    return result(all(checks.values()), reasons, metrics)


def model_gate():
    """Check the required ETA and cancellation model quality criteria."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    eta = joblib.load(ETA_MODEL_PATH)
    cancel = joblib.load(CANCEL_MODEL_PATH)
    baseline = np.full(
        len(test), float(train["delivery_time_min"].mean()), dtype=float
    )
    eta_predictions = np.asarray(eta.predict(test), dtype=float)
    eta_rmse = float(
        mean_squared_error(test["delivery_time_min"], eta_predictions) ** 0.5
    )
    baseline_rmse = float(
        mean_squared_error(test["delivery_time_min"], baseline) ** 0.5
    )
    probabilities = np.asarray(cancel.predict_proba(test)[:, 1], dtype=float)
    positive_rate = float(test["cancelled"].mean())
    pr_auc = float(average_precision_score(test["cancelled"], probabilities))
    checks = {
        "eta_rmse_at_least_30_percent_below_baseline": (
            eta_rmse <= baseline_rmse * 0.70
        ),
        "cancel_pr_auc_at_least_twice_positive_rate": (
            pr_auc >= 2 * positive_rate
        ),
        "predicted_probabilities_contain_no_nan": bool(
            np.isfinite(probabilities).all()
        ),
    }
    checks = {name: bool(passed) for name, passed in checks.items()}
    reasons = [name for name, passed in checks.items() if not passed]
    return result(
        all(checks.values()),
        reasons,
        {
            "eta_rmse": eta_rmse,
            "eta_baseline_rmse": baseline_rmse,
            "eta_required_rmse": baseline_rmse * 0.70,
            "cancel_pr_auc": pr_auc,
            "cancel_positive_rate": positive_rate,
            "cancel_required_pr_auc": 2 * positive_rate,
            "checks": checks,
        },
    )


def output_gate():
    """Check output domains for both saved pipelines on the test set."""
    test = pd.read_csv(TEST_PATH)
    eta = joblib.load(ETA_MODEL_PATH)
    cancel = joblib.load(CANCEL_MODEL_PATH)
    eta_predictions = np.asarray(eta.predict(test), dtype=float)
    labels = np.asarray(cancel.predict(test))
    checks = {
        "cancel_labels_only_0_or_1": set(labels.tolist()).issubset({0, 1}),
        "eta_predictions_all_positive": bool((eta_predictions > 0).all()),
    }
    checks = {name: bool(passed) for name, passed in checks.items()}
    reasons = [name for name, passed in checks.items() if not passed]
    return result(
        all(checks.values()),
        reasons,
        {
            "eta_minimum": float(eta_predictions.min()),
            "cancel_labels": sorted(set(labels.tolist())),
            "checks": checks,
        },
    )


def run_gates(train_path=TRAIN_PATH):
    """Run all gates and return their results and aggregate status."""
    gates = {
        "data_quality": data_quality_gate(train_path),
        "model": model_gate(),
        "output": output_gate(),
    }
    return gates, all(gate["passed"] for gate in gates.values())


def print_results(gates, overall):
    """Print reproducible machine-readable gate summaries."""
    for name, gate in gates.items():
        print(f"{name}_gate: {'PASS' if gate['passed'] else 'FAIL'}")
        print("reasons:", json.dumps(gate["reasons"], sort_keys=True))
        print("metrics:", json.dumps(gate["metrics"], sort_keys=True))
    print("overall:", "PASS" if overall else "FAIL")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--demo-failure",
        action="store_true",
        help="Deliberately make items constant to demonstrate a failed data gate.",
    )
    args = parser.parse_args()
    if args.demo_failure:
        with tempfile.TemporaryDirectory() as directory:
            failing_path = Path(directory) / "train_constant_items.csv"
            train = pd.read_csv(TRAIN_PATH)
            train["items"] = 1
            train.to_csv(failing_path, index=False)
            gates, overall = run_gates(failing_path)
    else:
        gates, overall = run_gates()
    print_results(gates, overall)
    raise SystemExit(0 if overall else 1)


if __name__ == "__main__":
    main()
