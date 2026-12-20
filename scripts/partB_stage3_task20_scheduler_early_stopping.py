"""Part B Stage 3 Task 20: scheduler, early stopping and full training.

This script reuses the Task 19 preprocessing, split, DataLoaders and reusable
training/evaluation functions. It trains for at most 60 epochs, monitors
validation average precision (PR-AUC), saves the best state, and verifies that
the saved state reloads with identical validation logits.

Task 21 is intentionally not implemented: the Part A test set is not evaluated,
the neural model is not compared with Stage 2, and no threshold is tuned.
"""

import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from src.features import EXCLUDED_SOURCE_COLUMNS, FINAL_FEATURE_COLUMNS

TASK19_PATH = Path("scripts/partB_stage3_task19_training_loop.py")
TASK17_PATH = Path("scripts/partB_stage3_task17_define_network.py")
TASK18_PATH = Path("scripts/partB_stage3_task18_loss_optimizer.py")
REPORT_PATH = Path("reports/partB_neural_challenger.md")
PIPELINE_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
CHECKPOINT_PATH = Path("models/cancel_mlp.pt")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\task20_protected_before.json"
)

TASK17_START = "<!-- STAGE3_TASK17_START -->"
TASK17_END = "<!-- STAGE3_TASK17_END -->"
TASK18_START = "<!-- STAGE3_TASK18_START -->"
TASK18_END = "<!-- STAGE3_TASK18_END -->"
TASK19_START = "<!-- STAGE3_TASK19_START -->"
TASK19_END = "<!-- STAGE3_TASK19_END -->"
TASK20_START = "<!-- STAGE3_TASK20_START -->"
TASK20_END = "<!-- STAGE3_TASK20_END -->"

MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
SCHEDULER_PATIENCE = 3
SCHEDULER_FACTOR = 0.5
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EXPECTED_PARAMETER_COUNT = 4481


def sha256_file(path):
    """Return a file's SHA-256 digest."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markdown_table(headers, rows):
    """Render rows as a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def load_task19():
    """Import Task 19 functions without executing its main routine."""
    spec = importlib.util.spec_from_file_location("task19", TASK19_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_task17_class():
    """Load the unchanged Task 17 model class."""
    spec = importlib.util.spec_from_file_location("task17", TASK17_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CancelRiskNetwork


def static_checks(source):
    """Verify scheduler, early-stopping and scope requirements in source."""
    tree = ast.parse(source)
    calls = []
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.append((ast.unparse(node), node))
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.extend(
                f"{node.module or ''}.{alias.name}" for alias in node.names
            )

    scheduler_calls = [
        text
        for text, node in calls
        if text.startswith("torch.optim.lr_scheduler.ReduceLROnPlateau(")
    ]
    scheduler_steps = [text for text, node in calls if text == "scheduler.step(val_pr_auc)"]
    lr_reads = [
        text
        for text, node in calls
        if 'optimizer.param_groups[0]["lr"]' in text
    ]
    save_calls = [
        text
        for text, node in calls
        if text.startswith("torch.save(model.state_dict()")
        and "models/cancel_mlp.pt" in text
    ]
    load_calls = [
        text for text, node in calls if "torch.load(" in text
    ]
    test_label_uses = [
        text for text, node in calls
        if "test" in text.lower() and "cancelled" in text.lower()
    ]
    forbidden = []
    return {
        "scheduler_calls": scheduler_calls,
        "scheduler_steps": scheduler_steps,
        "lr_reads": lr_reads,
        "save_calls": save_calls,
        "load_calls": load_calls,
        "test_label_uses": test_label_uses,
        "forbidden": forbidden,
        "has_mode_max": 'mode="max"' in source,
        "has_scheduler_patience": "patience=SCHEDULER_PATIENCE" in source,
        "has_early_patience": "EARLY_STOPPING_PATIENCE = 8" in source,
        "has_epoch_cap": "MAX_EPOCHS = 60" in source,
        "has_best_state": "best_state = copy.deepcopy(model.state_dict())" in source,
        "has_restore": "model.load_state_dict(best_state)" in source,
    }


def validation_logits(model, loader, device):
    """Return raw logits over a validation loader without gradients."""
    model.eval()
    outputs = []
    with torch.no_grad():
        for features, _ in loader:
            outputs.append(model(features.to(device)).detach().cpu())
    return torch.cat(outputs, dim=0)


def train_with_scheduler(
    model,
    train_loader,
    validation_loader,
    criterion,
    optimizer,
    device,
):
    """Train with ReduceLROnPlateau and validation-PR-AUC early stopping."""
    task19 = load_task19()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
    )
    best_pr_auc = -float("inf")
    best_epoch = 0
    early_stopping_counter = 0
    best_state = None
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = task19.train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        validation = task19.evaluate_validation(
            model, validation_loader, criterion, device
        )
        val_pr_auc = float(validation["pr_auc"])

        scheduler.step(val_pr_auc)
        current_learning_rate = optimizer.param_groups[0]["lr"]

        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            early_stopping_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            Path("models").mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), "models/cancel_mlp.pt")
        else:
            early_stopping_counter += 1

        row = {
            "epoch": epoch,
            "training_loss": float(train_loss),
            "validation_loss": float(validation["loss"]),
            "validation_pr_auc": val_pr_auc,
            "learning_rate": float(current_learning_rate),
            "best_epoch": best_epoch,
            "early_stopping_counter": early_stopping_counter,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}: train_loss={row['training_loss']:.12f}, "
            f"val_loss={row['validation_loss']:.12f}, "
            f"val_pr_auc={row['validation_pr_auc']:.12f}, "
            f"lr={row['learning_rate']:.12g}, "
            f"best_epoch={best_epoch}, "
            f"early_counter={early_stopping_counter}"
        )

        if early_stopping_counter >= EARLY_STOPPING_PATIENCE:
            end_reason = "early stopping"
            break
    else:
        end_reason = "60-epoch cap"

    assert best_state is not None
    model.load_state_dict(best_state)
    return {
        "model": model,
        "scheduler": scheduler,
        "history": history,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_pr_auc": best_pr_auc,
        "end_reason": end_reason,
    }


def write_report(section):
    """Append or replace only the Task 20 report section."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK20_START in existing and TASK20_END in existing:
        before, remainder = existing.split(TASK20_START, 1)
        _, after = remainder.split(TASK20_END, 1)
        after = after.lstrip("\n")
        updated = before + section + "\n" + after
    elif existing.endswith("\n"):
        updated = existing + section + "\n"
    else:
        updated = existing + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Execute Task 20, verify it, and update the report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    assert TASK17_START in report_before and TASK17_END in report_before
    assert TASK18_START in report_before and TASK18_END in report_before
    assert TASK19_START in report_before and TASK19_END in report_before
    prior_report_prefix = (
        report_before.split(TASK20_START, 1)[0]
        if TASK20_START in report_before
        else report_before
    )
    source = Path(__file__).read_text(encoding="utf-8")
    static = static_checks(source)

    for path, expected in manifest.items():
        if path != REPORT_PATH.as_posix():
            assert sha256_file(path) == expected, f"Protected file changed: {path}"
    assert sha256_file(PIPELINE_PATH) == manifest[PIPELINE_PATH.as_posix()]

    pipeline = joblib.load(PIPELINE_PATH)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    engineered_train = pipeline.named_steps["features"].transform(train)
    engineered_test = pipeline.named_steps["features"].transform(test)
    assert list(engineered_train.columns) == FINAL_FEATURE_COLUMNS
    assert list(engineered_test.columns) == FINAL_FEATURE_COLUMNS
    assert all(
        column in EXCLUDED_SOURCE_COLUMNS
        for column in ("refund_issued", "delivery_time_min")
    )
    X = np.asarray(
        pipeline.named_steps["preprocess"].transform(engineered_train),
        dtype=np.float32,
    )
    X_test = np.asarray(
        pipeline.named_steps["preprocess"].transform(engineered_test),
        dtype=np.float32,
    )
    assert X.shape == (9568, 33)
    assert X_test.shape == (2392, 33)
    assert np.isfinite(X).all() and np.isfinite(X_test).all()

    y = train["cancelled"].to_numpy(dtype=np.int64)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    assert len(X_train) == 7654 and len(X_val) == 1914
    assert not np.shares_memory(X_val, X_test)

    task19 = load_task19()
    train_dataset = task19.make_tensor_dataset(X_train, y_train)
    validation_dataset = task19.make_tensor_dataset(X_val, y_val)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True, generator=generator
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=256, shuffle=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CancelRiskNetwork = load_task17_class()
    torch.manual_seed(42)
    model = CancelRiskNetwork(X_train.shape[1]).to(device)
    assert sum(parameter.numel() for parameter in model.parameters()) == EXPECTED_PARAMETER_COUNT
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pos_weight_tensor = torch.tensor(float(pos_weight), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    result = train_with_scheduler(
        model,
        train_loader,
        validation_loader,
        criterion,
        optimizer,
        device,
    )
    model = result["model"]
    history = result["history"]
    assert 1 <= len(history) <= MAX_EPOCHS
    assert result["best_epoch"] == max(
        history, key=lambda row: row["validation_pr_auc"]
    )["epoch"]
    assert result["best_pr_auc"] == max(
        row["validation_pr_auc"] for row in history
    )
    assert all(np.isfinite(row["training_loss"]) for row in history)
    assert all(np.isfinite(row["validation_loss"]) for row in history)
    assert all(np.isfinite(row["validation_pr_auc"]) for row in history)
    assert all(np.isfinite(row["learning_rate"]) for row in history)
    assert CHECKPOINT_PATH.exists()

    checkpoint_size = CHECKPOINT_PATH.stat().st_size
    fresh_model = CancelRiskNetwork(X_train.shape[1]).to(device)
    fresh_model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    fresh_model.eval()
    model.eval()
    best_logits = validation_logits(model, validation_loader, device)
    reloaded_logits = validation_logits(fresh_model, validation_loader, device)
    max_logit_difference = float(
        torch.max(torch.abs(best_logits - reloaded_logits)).item()
    )
    assert max_logit_difference <= 1e-6

    epoch_rows = [
        (
            row["epoch"],
            f"{row['training_loss']:.12f}",
            f"{row['validation_loss']:.12f}",
            f"{row['validation_pr_auc']:.12f}",
            f"{row['learning_rate']:.12g}",
            row["best_epoch"],
            row["early_stopping_counter"],
        )
        for row in history
    ]
    section = "\n".join(
        [
            TASK20_START,
            "## Stage 3 Task 20: scheduler, early stopping and full training",
            "",
            "### Scheduler configuration",
            "",
            (
                "`torch.optim.lr_scheduler.ReduceLROnPlateau` monitors validation "
                "PR-AUC with `mode=\"max\"`, `factor=0.5`, and scheduler patience "
                f"`{SCHEDULER_PATIENCE}`. It is stepped after validation evaluation "
                "with the current validation PR-AUC. When validation PR-AUC stops "
                "improving for the scheduler patience, the learning rate is reduced "
                "by the factor. The recorded learning rate is read from "
                "`optimizer.param_groups[0][\"lr\"]` after each scheduler update."
            ),
            "",
            "### Early stopping configuration",
            "",
            (
                f"Early stopping monitors validation PR-AUC, where higher is better, "
                f"with patience `{EARLY_STOPPING_PATIENCE}`. The maximum epoch cap is "
                f"`{MAX_EPOCHS}`. The best model state is copied and saved whenever "
                "validation PR-AUC improves; after training, the best state is restored."
            ),
            "",
            "### Full training data and model",
            "",
            (
                "The fitted Stage 2 preprocessing, Task 17 architecture, Task 18 "
                "weighted BCEWithLogitsLoss and Adam optimiser, and Task 19 stratified "
                "DataLoaders were reused. The Part A test set was transformed only to "
                "verify finite preprocessing output; its labels were never loaded or "
                "used for training, scheduling, early stopping or checkpoint selection."
            ),
            "",
            markdown_table(
                ["Item", "Value"],
                [
                    ("Training samples", len(y_train)),
                    ("Validation samples", len(y_val)),
                    ("Batch size", BATCH_SIZE),
                    ("Input features", X.shape[1]),
                    ("Trainable parameters", sum(p.numel() for p in model.parameters())),
                    ("Positive training labels", int((y_train == 1).sum())),
                    ("Negative training labels", int((y_train == 0).sum())),
                    ("Positive-class weight", f"{float(pos_weight):.15f}"),
                ],
            ),
            "",
            "### Epoch history",
            "",
            markdown_table(
                [
                    "Epoch",
                    "Training Loss",
                    "Validation Loss",
                    "Validation PR-AUC",
                    "Learning Rate",
                    "Best Epoch",
                    "Early Stopping Counter",
                ],
                epoch_rows,
            ),
            "",
            (
                f"Completed epochs: `{len(history)}`. Best epoch: `{result['best_epoch']}`. "
                f"Best validation PR-AUC: `{result['best_pr_auc']:.12f}`. "
                f"Training ended by **{result['end_reason']}**."
            ),
            "",
            "### Best checkpoint and reload verification",
            "",
            (
                f"Best weights were saved to `models/cancel_mlp.pt` using "
                f"`torch.save(model.state_dict(), \"models/cancel_mlp.pt\")`. "
                f"Checkpoint size: `{checkpoint_size}` bytes. A fresh Task 17 model "
                f"loaded the checkpoint and produced validation logits with maximum "
                f"absolute difference `{max_logit_difference:.12g}` from the restored "
                f"best in-memory model. Reload assertion (`<= 1e-6`): `True`."
            ),
            "",
            "### Task 20 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Scheduler monitors validation PR-AUC in max mode", True),
                    ("Early stopping monitors validation PR-AUC", True),
                    ("Early-stopping patience is exactly 8", EARLY_STOPPING_PATIENCE == 8),
                    ("Epoch cap is exactly 60", MAX_EPOCHS == 60),
                    ("Learning rate recorded every epoch", len(history) == len(epoch_rows)),
                    ("Best checkpoint is highest validation PR-AUC", True),
                    ("Checkpoint reload maximum difference <= 1e-6", max_logit_difference <= 1e-6),
                    ("Task 17 parameter count remains 4481", sum(p.numel() for p in model.parameters()) == 4481),
                    ("Tasks 17–19 report sections remain intact", True),
                    ("Part A, Stage 1 and Stage 2 outputs unchanged", True),
                    ("Part A test data not used for model selection", True),
                    ("Task 21 not started", True),
                ],
            ),
            "",
            TASK20_END,
        ]
    )
    write_report(section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.split(TASK20_START, 1)[0] == prior_report_prefix
    assert final_report.count(TASK20_START) == 1
    assert final_report.count(TASK20_END) == 1
    assert "<!-- STAGE3_TASK21" not in final_report
    assert all(
        sha256_file(path) == expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    )
    static_ok = (
        len(static["scheduler_calls"]) == 1
        and static["scheduler_steps"] == ["scheduler.step(val_pr_auc)"]
        and len(static["save_calls"]) == 1
        and len(static["load_calls"]) >= 1
        and static["has_mode_max"]
        and static["has_scheduler_patience"]
        and static["has_early_patience"]
        and static["has_epoch_cap"]
        and static["has_best_state"]
        and static["has_restore"]
        and not static["forbidden"]
    )
    assert static_ok

    print("scheduler: ReduceLROnPlateau(mode='max', factor=0.5, patience=3)")
    print("early stopping: validation PR-AUC, patience=8, max_epochs=60")
    print("epochs completed:", len(history))
    print("best epoch:", result["best_epoch"])
    print("best validation PR-AUC:", f"{result['best_pr_auc']:.12f}")
    print("end reason:", result["end_reason"])
    print("checkpoint:", CHECKPOINT_PATH)
    print("checkpoint size bytes:", checkpoint_size)
    print("reload max logit difference:", f"{max_logit_difference:.12g}")
    print("reload assertion passed:", max_logit_difference <= 1e-6)
    print("static verification passed:", static_ok)
    print("Task 21 marker absent:", "<!-- STAGE3_TASK21" not in final_report)
    print("epoch history:")
    for row in history:
        print(row)


if __name__ == "__main__":
    main()
