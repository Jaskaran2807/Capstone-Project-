"""Run Part B Stage 1 Task 1: problem framing and baseline RMSE.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage1_baseline.py

The baseline mean is learned only from data/train.csv. The test target is used
only after that choice to report RMSE; it never influences any decision.
"""

from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_eta_model.md")

TARGET = "delivery_time_min"
START_MARKER = "<!-- STAGE1_TASK1_START -->"
END_MARKER = "<!-- STAGE1_TASK1_END -->"
REQUIRED_IMPROVEMENT = 0.30


def load_split():
    """Load the existing Part A split and check the target column."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    assert TARGET in train.columns and TARGET in test.columns, (
        f"Both split files must contain {TARGET}."
    )
    assert len(train) == 9568 and len(test) == 2392, (
        "Expected the existing Part A split sizes: 9568 train and 2392 test rows."
    )
    assert train[TARGET].notna().all(), "Training target must have no missing values."
    assert test[TARGET].notna().all(), "Test target must have no missing values."
    return train, test


def baseline_results(train, test):
    """Compute the training-mean baseline and its test RMSE."""
    # The prediction value comes from the training set only.
    baseline_mean = float(train[TARGET].mean())
    predictions = np.full(len(test), baseline_mean, dtype=float)

    # The test target is used here only to report the already-chosen baseline.
    actual = test[TARGET].to_numpy(dtype=float)
    errors = actual - predictions
    baseline_rmse = float(np.sqrt(np.mean(errors**2)))

    required_rmse = float((1 - REQUIRED_IMPROVEMENT) * baseline_rmse)
    required_reduction = float(REQUIRED_IMPROVEMENT * baseline_rmse)

    assert np.isfinite(baseline_mean) and np.isfinite(baseline_rmse)
    assert baseline_rmse > 0 and required_rmse < baseline_rmse

    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "baseline_mean": baseline_mean,
        "baseline_rmse": baseline_rmse,
        "required_rmse": required_rmse,
        "required_reduction": required_reduction,
    }


def build_section(results):
    """Build the Task 1 report section from calculated values."""
    return "\n".join(
        [
            START_MARKER,
            "## Stage 1 Task 1: problem framing",
            "",
            "Business brief: show customers a delivery-time estimate they can trust.",
            "",
            "| Item | Decision |",
            "|---|---|",
            f"| Target | `{TARGET}` |",
            "| Problem type | Supervised regression |",
            "| Success metric | Root mean squared error (RMSE), measured in minutes |",
            "| Training data | `data/train.csv` |",
            "| Test data | `data/test.csv` |",
            "| Baseline | Predict the training-set mean delivery time for every order in the test set |",
            "",
            f"The baseline mean was calculated only from `data/train.csv` and is "
            f"{results['baseline_mean']:.6f} minutes. Applying that same constant prediction "
            f"to all {results['test_rows']} rows of `data/test.csv` gives a baseline test "
            f"RMSE of {results['baseline_rmse']:.6f} minutes.",
            "",
            "The test target is used only to calculate this already-chosen baseline's RMSE. "
            "It is not used to choose, tune or alter the baseline.",
            "",
            "### Success criterion",
            "",
            f"The final model must reduce test RMSE by at least 30 percent relative to the "
            f"baseline. Equivalently, final test RMSE must be at most "
            f"{results['required_rmse']:.6f} minutes, a reduction of at least "
            f"{results['required_reduction']:.6f} minutes from the baseline.",
            "",
            "### Reporting-only rule for test RMSE",
            "",
            "The baseline test RMSE and every later test RMSE are reporting figures only. "
            "The test set must not be used for model selection, tuning, feature selection, "
            "early stopping or any other decision. All such decisions must use only "
            "training/validation data, and test figures are reported after decisions are made.",
            END_MARKER,
        ]
    )


def write_report(results):
    """Create the Stage 1 report or replace only the Task 1 marked section."""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    section = build_section(results)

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
    """Run Task 1 and print every reported number."""
    train, test = load_split()
    results = baseline_results(train, test)

    print(f"train rows: {results['train_rows']}")
    print(f"test rows: {results['test_rows']}")
    print(f"target: {TARGET}")
    print(f"baseline mean from train: {results['baseline_mean']:.6f} minutes")
    print(f"baseline test RMSE: {results['baseline_rmse']:.6f} minutes")
    print(f"30 percent reduction required: {results['required_reduction']:.6f} minutes")
    print(f"maximum final test RMSE for success: {results['required_rmse']:.6f} minutes")
    print(f"updated {REPORT_PATH}")

    write_report(results)


if __name__ == "__main__":
    main()
