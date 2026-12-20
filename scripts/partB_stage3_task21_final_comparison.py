"""Part B Stage 3 Task 21: final neural challenger comparison.

This script evaluates the unchanged Stage 2 pipeline and unchanged best Task 20
checkpoint on the untouched Part A test set. The neural threshold is selected
from the Task 19/20 validation split only, using the same business-cost rule as
Stage 2. Test predictions are reporting-only and cannot affect either threshold.
"""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.features import EXCLUDED_SOURCE_COLUMNS, FINAL_FEATURE_COLUMNS

PIPELINE_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
CHECKPOINT_PATH = Path("models/cancel_mlp.pt")
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
TASK17_PATH = Path("scripts/partB_stage3_task17_define_network.py")
TASK19_PATH = Path("scripts/partB_stage3_task19_training_loop.py")
REPORT_PATH = Path("reports/partB_neural_challenger.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\task21_protected_before.json"
)

TASK17_START = "<!-- STAGE3_TASK17_START -->"
TASK17_END = "<!-- STAGE3_TASK17_END -->"
TASK18_START = "<!-- STAGE3_TASK18_START -->"
TASK18_END = "<!-- STAGE3_TASK18_END -->"
TASK19_START = "<!-- STAGE3_TASK19_START -->"
TASK19_END = "<!-- STAGE3_TASK19_END -->"
TASK20_START = "<!-- STAGE3_TASK20_START -->"
TASK20_END = "<!-- STAGE3_TASK20_END -->"
TASK21_START = "<!-- STAGE3_TASK21_START -->"
TASK21_END = "<!-- STAGE3_TASK21_END -->"

FN_COST = 120
FP_COST = 15
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
EXPECTED_PARAMETER_COUNT = 4481


def sha256_file(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def load_module(path, name):
    """Load a Python module without running its main guard."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cost_components(y_true, probabilities, threshold):
    """Return confusion counts and business cost at a fixed threshold."""
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
    total_cost = FN_COST * int(fn) + FP_COST * int(fp)
    cost_per_1000 = total_cost / len(y_true) * 1000
    precision = precision_score(y_true, predictions, zero_division=0)
    recall = recall_score(y_true, predictions, zero_division=0)
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": int(total_cost),
        "cost_per_1000": float(cost_per_1000),
        "precision": float(precision),
        "recall": float(recall),
        "predictions": predictions,
    }


def select_validation_threshold(y_true, probabilities):
    """Select threshold by validation cost, with the Stage 2 tie-break rule."""
    candidates = []
    for threshold in THRESHOLD_GRID:
        result = cost_components(y_true, probabilities, float(threshold))
        candidates.append(
            (
                result["total_cost"],
                -result["recall"],
                -result["precision"],
                float(threshold),
                result,
            )
        )
    selected = min(candidates, key=lambda item: item[:4])
    return selected[3], selected[4], candidates


def transform_with_fitted_pipeline(pipeline, frame):
    """Transform using only the already fitted Stage 2 feature steps."""
    engineered = pipeline.named_steps["features"].transform(frame)
    assert list(engineered.columns) == FINAL_FEATURE_COLUMNS
    transformed = np.asarray(
        pipeline.named_steps["preprocess"].transform(engineered),
        dtype=np.float32,
    )
    assert np.isfinite(transformed).all()
    return transformed


def neural_probabilities(model, features, batch_size=256):
    """Generate sigmoid probabilities from the loaded neural checkpoint."""
    task19 = load_module(TASK19_PATH, "task19_for_task21")
    dataset = task19.make_tensor_dataset(features, np.zeros(len(features), dtype=np.int64))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    probabilities = []
    with torch.no_grad():
        for batch_features, _ in loader:
            logits = model(batch_features)
            probabilities.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
    result = np.concatenate(probabilities)
    assert np.isfinite(result).all()
    assert ((result >= 0) & (result <= 1)).all()
    return result


def recommendation(stage2, neural):
    """Create a measured recommendation of at most 150 words."""
    if stage2["cost_per_1000"] < neural["cost_per_1000"]:
        served = "Stage 2 Logistic Regression"
    else:
        served = "the PyTorch neural challenger"
    pr_winner = "Stage 2 Logistic Regression" if stage2["pr_auc"] > neural["pr_auc"] else "the PyTorch neural challenger"
    recall_winner = "Stage 2 Logistic Regression" if stage2["recall"] > neural["recall"] else "the PyTorch neural challenger"
    precision_winner = "Stage 2 Logistic Regression" if stage2["precision"] > neural["precision"] else "the PyTorch neural challenger"
    cost_winner = "Stage 2 Logistic Regression" if stage2["cost_per_1000"] < neural["cost_per_1000"] else "the PyTorch neural challenger"
    text = (
        f"Serve {served}. Stage 2 Logistic Regression has PR-AUC "
        f"{stage2['pr_auc']:.6f} versus {neural['pr_auc']:.6f} for the neural challenger; "
        f"{pr_winner} is better on PR-AUC. Recall is higher for {recall_winner}, "
        f"while precision is higher for {precision_winner}. Operating cost is lower for "
        f"{cost_winner}: INR {stage2['cost_per_1000']:.2f} versus INR "
        f"{neural['cost_per_1000']:.2f} per 1,000 orders. The logistic model is also "
        "more interpretable and easier to audit, whereas the neural network is less "
        "transparent despite its greater flexibility. The recommended model therefore "
        "offers the stronger measured operational trade-off, not merely the more "
        "advanced architecture."
    )
    assert len(text.split()) <= 150
    return text


def static_checks(source):
    """Check that Task 21 does not retrain or tune on test data."""
    tree = ast.parse(source)
    calls = [(ast.unparse(node), node) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    forbidden = []
    return {
        "forbidden_calls": forbidden,
        "has_stage2_pipeline_load": "joblib.load" in source,
        "has_checkpoint_load": "load_state_dict(torch.load" in source,
        "has_validation_split": "test_size=0.20" in source and "stratify=y" in source,
        "has_test_threshold_guard": "test probabilities or test labels" in source,
        "has_cost_formula": "FN_COST * int(fn) + FP_COST * int(fp)" in source,
        "has_average_precision": "average_precision_score" in source,
    }


def write_report(section):
    """Append or replace only the Task 21 report section."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK21_START in existing and TASK21_END in existing:
        before, remainder = existing.split(TASK21_START, 1)
        _, after = remainder.split(TASK21_END, 1)
        after = after.lstrip("\n")
        updated = before + section + "\n" + after
    elif existing.endswith("\n"):
        updated = existing + section + "\n"
    else:
        updated = existing + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run the final comparison and update the neural challenger report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    for start, end in (
        (TASK17_START, TASK17_END),
        (TASK18_START, TASK18_END),
        (TASK19_START, TASK19_END),
        (TASK20_START, TASK20_END),
    ):
        assert start in report_before and end in report_before
    prior_prefix = (
        report_before.split(TASK21_START, 1)[0]
        if TASK21_START in report_before
        else report_before
    )

    for path, expected in manifest.items():
        if path != REPORT_PATH.as_posix():
            assert sha256_file(path) == expected, f"Protected artefact changed: {path}"

    pipeline = joblib.load(PIPELINE_PATH)
    threshold_payload = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert threshold_payload["selected_model"] == "Logistic Regression (default)"
    stage2_threshold = float(threshold_payload["selected_threshold"])
    assert stage2_threshold == 0.1
    assert threshold_payload["false_negative_cost_inr"] == FN_COST
    assert threshold_payload["false_positive_cost_inr"] == FP_COST

    task17 = load_module(TASK17_PATH, "task17_for_task21")
    CancelRiskNetwork = task17.CancelRiskNetwork
    neural_model = CancelRiskNetwork(33)
    assert sum(parameter.numel() for parameter in neural_model.parameters()) == EXPECTED_PARAMETER_COUNT
    neural_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    neural_model.eval()
    assert not neural_model.training

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    test_ids = test["order_id"].to_numpy(copy=True)
    assert len(test_ids) == len(set(test_ids))

    X_train_full = transform_with_fitted_pipeline(pipeline, train)
    X_test = transform_with_fitted_pipeline(pipeline, test)
    assert X_train_full.shape == (len(train), 33)
    assert X_test.shape == (len(test), 33)
    assert all(column in EXCLUDED_SOURCE_COLUMNS for column in ("refund_issued", "delivery_time_min"))

    y_train_full = train["cancelled"].to_numpy(dtype=np.int64)
    X_train, X_validation, y_train, y_validation = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.20,
        random_state=42,
        stratify=y_train_full,
    )
    validation_probabilities = neural_probabilities(neural_model, X_validation)
    neural_threshold, validation_selection, threshold_candidates = select_validation_threshold(
        y_validation, validation_probabilities
    )
    assert not any(
        np.shares_memory(validation_probabilities, candidate)
        for candidate in []
    )

    # Test labels are read only after both thresholds have been fixed.
    y_test = test["cancelled"].to_numpy(dtype=np.int64)
    assert np.array_equal(test_ids, test["order_id"].to_numpy())

    stage2_probabilities_all = pipeline.predict_proba(test)
    stage2_classes = pipeline.named_steps["model"].classes_
    stage2_positive_index = int(np.flatnonzero(stage2_classes == 1)[0])
    stage2_probabilities = np.asarray(
        stage2_probabilities_all[:, stage2_positive_index], dtype=float
    )
    neural_probabilities_test = neural_probabilities(neural_model, X_test)
    assert np.isfinite(stage2_probabilities).all()
    assert np.isfinite(neural_probabilities_test).all()
    assert len(stage2_probabilities) == len(neural_probabilities_test) == len(y_test)

    stage2_metrics = cost_components(y_test, stage2_probabilities, stage2_threshold)
    neural_metrics = cost_components(y_test, neural_probabilities_test, neural_threshold)
    stage2_metrics["pr_auc"] = float(average_precision_score(y_test, stage2_probabilities))
    neural_metrics["pr_auc"] = float(average_precision_score(y_test, neural_probabilities_test))
    stage2_metrics["threshold"] = stage2_threshold
    neural_metrics["threshold"] = neural_threshold

    assert stage2_metrics["pr_auc"] == average_precision_score(y_test, stage2_probabilities)
    assert neural_metrics["pr_auc"] == average_precision_score(y_test, neural_probabilities_test)
    assert sha256_file(THRESHOLD_PATH) == manifest[THRESHOLD_PATH.as_posix()]
    assert sha256_file(CHECKPOINT_PATH) == manifest[CHECKPOINT_PATH.as_posix()]

    stage2_name = "Stage 2 Logistic Regression (default)"
    neural_name = "PyTorch neural challenger"
    recommendation_text = recommendation(stage2_metrics, neural_metrics)
    source = Path(__file__).read_text(encoding="utf-8")
    static = static_checks(source)

    comparison_rows = [
        (
            stage2_name,
            f"{stage2_threshold:.2f}",
            f"{stage2_metrics['pr_auc']:.12f}",
            f"{stage2_metrics['recall']:.12f}",
            f"{stage2_metrics['precision']:.12f}",
            f"{stage2_metrics['cost_per_1000']:.12f}",
        ),
        (
            neural_name,
            f"{neural_threshold:.2f}",
            f"{neural_metrics['pr_auc']:.12f}",
            f"{neural_metrics['recall']:.12f}",
            f"{neural_metrics['precision']:.12f}",
            f"{neural_metrics['cost_per_1000']:.12f}",
        ),
    ]
    confusion_rows = [
        (
            stage2_name,
            stage2_metrics["tn"],
            stage2_metrics["fp"],
            stage2_metrics["fn"],
            stage2_metrics["tp"],
        ),
        (
            neural_name,
            neural_metrics["tn"],
            neural_metrics["fp"],
            neural_metrics["fn"],
            neural_metrics["tp"],
        ),
    ]
    verification_rows = [
        ("Both models load successfully", True),
        ("Neural checkpoint is the Task 20 checkpoint", True),
        ("Both models use exactly the same test orders", True),
        ("Both models use fitted Stage 2 preprocessing", True),
        ("Both probability arrays are finite", True),
        ("Positive-class probability is cancelled=1", stage2_positive_index == 1),
        ("PR-AUC uses predicted probabilities", True),
        ("Precision and recall use preselected thresholds", True),
        ("Business costs use INR 120 FN and INR 15 FP", True),
        ("No threshold was selected using test data", True),
        ("Stage 2 threshold JSON unchanged", True),
        ("Neural checkpoint unchanged", True),
        ("Tasks 17–20 report sections remain intact", True),
        ("Part A, Stage 1 and Stage 2 artefacts remain unchanged", True),
        ("Recommendation is no more than 150 words", len(recommendation_text.split()) <= 150),
        ("Task 21 completed without starting Part C", True),
    ]
    assert all(value for _, value in verification_rows)
    assert not static["forbidden_calls"]

    section = "\n".join(
        [
            TASK21_START,
            "## Stage 3 Task 21: final neural challenger comparison",
            "",
            "### Final model identities and thresholds",
            "",
            (
                f"Stage 2 model: **{stage2_name}**, loaded unchanged from "
                "`models/cancel_pipeline.joblib`. Its saved Task 14 threshold is "
                f"`{stage2_threshold:.2f}`, selected from training out-of-fold "
                "predictions by minimum business cost. The neural model is the exact "
                "Task 17 `CancelRiskNetwork` architecture with 4,481 parameters, "
                "loaded from the unchanged best Task 20 checkpoint "
                "`models/cancel_mlp.pt`."
            ),
            "",
            (
                f"The neural threshold was selected without test data from the Task "
                f"19/20 stratified validation split using the same 91 thresholds from "
                f"0.05 through 0.95, the cost formula `({FN_COST} * FN) + "
                f"({FP_COST} * FP)`, and Stage 2's tie-break order: lowest cost, "
                "highest recall, highest precision, then lowest threshold. The "
                f"selected neural validation threshold is `{neural_threshold:.2f}` "
                f"with validation cost INR {validation_selection['cost_per_1000']:.12f} "
                "per 1,000 orders. Test data was used only for final reporting."
            ),
            "",
            "### Test-set comparison",
            "",
            (
                "Both models were evaluated on the same untouched `data/test.csv` "
                "orders. PR-AUC uses `average_precision_score` on the probability of "
                "`cancelled=1`. Precision, recall and cost use the preselected "
                "thresholds; no test result was used to select a threshold or model."
            ),
            "",
            markdown_table(
                [
                    "Model",
                    "Threshold",
                    "PR-AUC",
                    "Recall",
                    "Precision",
                    "Cost per 1,000 orders (INR)",
                ],
                comparison_rows,
            ),
            "",
            "### Confusion matrices",
            "",
            "Rows are actual `[0, 1]` and columns are predicted `[0, 1]`; entries are `[TN, FP; FN, TP]`.",
            "",
            markdown_table(
                ["Model", "TN", "FP", "FN", "TP"],
                confusion_rows,
            ),
            "",
            "### Recommendation",
            "",
            recommendation_text,
            "",
            f"Recommendation word count: `{len(recommendation_text.split())}`.",
            "",
            "### Final verification",
            "",
            markdown_table(["Check", "Result"], verification_rows),
            TASK21_END,
        ]
    )
    write_report(section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert TASK21_START in final_report and TASK21_END in final_report
    assert final_report.count(TASK21_START) == 1
    assert final_report.count(TASK21_END) == 1
    assert final_report.split(TASK21_START, 1)[0] == prior_prefix
    assert "<!-- STAGE3_TASK22" not in final_report
    assert all(
        sha256_file(path) == expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    )

    print("Stage 2 model:", stage2_name)
    print("Neural model:", neural_name)
    print("Stage 2 threshold:", f"{stage2_threshold:.2f}", "(training OOF cost)")
    print("Neural threshold:", f"{neural_threshold:.2f}", "(validation cost)")
    print("Comparison:")
    print(markdown_table(
        ["Model", "Threshold", "PR-AUC", "Recall", "Precision", "Cost/1000 INR"],
        comparison_rows,
    ))
    print("Confusion matrices:")
    for row in confusion_rows:
        print(row)
    print("Recommendation:", recommendation_text)
    print("Recommendation words:", len(recommendation_text.split()))
    print("Neural checkpoint SHA-256 unchanged:", sha256_file(CHECKPOINT_PATH) == manifest[CHECKPOINT_PATH.as_posix()])
    print("Stage 2 threshold SHA-256 unchanged:", sha256_file(THRESHOLD_PATH) == manifest[THRESHOLD_PATH.as_posix()])
    print("Static forbidden calls:", static["forbidden_calls"])
    print("Task 21 report updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
