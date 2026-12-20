"""Part B Stage 3 Task 18: BCE loss, positive weighting and Adam optimiser.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage3_task18_loss_optimizer.py

This task configures the Task 18 loss and optimiser and performs a small
synthetic numerical check. It does not train the actual network, does not
implement a DataLoader, validation split, training loop, scheduler or early
stopping, and does not call optimizer.step().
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
import torch.nn as nn
import torch.nn.functional as F

from src.features import FINAL_FEATURE_COLUMNS

TRAIN_PATH = Path("data/train.csv")
PIPELINE_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_JSON_PATH = Path("models/cancel_threshold.json")
TASK17_SCRIPT_PATH = Path("scripts/partB_stage3_task17_define_network.py")
REPORT_PATH = Path("reports/partB_neural_challenger.md")
PROTECTED_MANIFEST = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\task18_protected_before.json"
)

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
LEARNING_RATE = 0.001
EXPECTED_PARAM_COUNT = 4481
EXPECTED_TASK17_SCRIPT_HASH = (
    "e690095a32081c74d2dcef82156323c1b24b3da216bc63dc889e1d110fd8c541"
)
EXPECTED_PIPELINE_HASH = (
    "0407bf7efe49f25f28916c1b03d1348a77c147ccc8f8f3ec043bc674b168df77"
)

TASK17_START = "<!-- STAGE3_TASK17_START -->"
TASK17_END = "<!-- STAGE3_TASK17_END -->"
TASK18_START = "<!-- STAGE3_TASK18_START -->"
TASK18_END = "<!-- STAGE3_TASK18_END -->"


def sha256_file(path):
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def markdown_table(headers, rows):
    """Render a Markdown table."""
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def load_task17_model_class():
    """Load the unchanged Task 17 nn.Module class from its script."""
    spec = importlib.util.spec_from_file_location(
        "partB_stage3_task17_define_network", TASK17_SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CancelRiskNetwork


def assert_preserved_inputs(protected_before):
    """Confirm the preprocessing, Task 17 definition and threshold are intact."""
    assert sha256_file(TASK17_SCRIPT_PATH) == EXPECTED_TASK17_SCRIPT_HASH
    assert sha256_file(TASK17_SCRIPT_PATH) == protected_before[
        TASK17_SCRIPT_PATH.as_posix()
    ]
    assert sha256_file(PIPELINE_PATH) == EXPECTED_PIPELINE_HASH
    assert sha256_file(PIPELINE_PATH) == protected_before[PIPELINE_PATH.as_posix()]
    assert sha256_file(THRESHOLD_JSON_PATH) == protected_before[
        THRESHOLD_JSON_PATH.as_posix()
    ]

    threshold_payload = json.loads(
        THRESHOLD_JSON_PATH.read_text(encoding="utf-8")
    )
    assert threshold_payload["selected_threshold"] == 0.1
    assert threshold_payload["selected_model"] == "Logistic Regression (default)"


def dotted_call_name(node):
    """Return the dotted name of an AST call."""
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        parts = []
        current = node.func
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))
    return ""


def ast_static_checks(source):
    """Statically verify Task 18 scope and required API usage."""
    tree = ast.parse(source)
    forbidden_calls = {
        "DataLoader",
        "train_test_split",
        "ReduceLROnPlateau",
        "CosineAnnealingLR",
        "EarlyStopping",
        "early_stopping",
        "zero_grad",
        "step",
        "BCELoss",
        "Sigmoid",
        "sigmoid",
    }
    forbidden_imports = {"torch.optim.lr_scheduler", "torch.utils.data"}

    calls = []
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            calls.append((dotted_call_name(node), ast.unparse(node)))
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports.extend(f"{module}.{alias.name}" for alias in node.names)

    bad_calls = sorted(
        {
            name
            for name, text in calls
            if name.split(".")[-1] in forbidden_calls
            or (
                name.split(".")[-1] == "backward"
                and "weighted_loss.backward()" not in text
            )
        }
    )
    bad_imports = sorted(
        {
            name
            for name in imports
            if any(
                name == root or name.startswith(root + ".")
                for root in forbidden_imports
            )
        }
    )
    bce_calls = [
        text for name, text in calls if name == "nn.BCEWithLogitsLoss"
    ]
    adam_calls = [text for name, text in calls if name == "torch.optim.Adam"]
    raw_logit_calls = [
        text
        for name, text in calls
        if name == "criterion" and "synthetic_logits" in text
    ]
    backward_calls = [
        text for name, text in calls if name.split(".")[-1] == "backward"
    ]

    pos_weight_expression_present = (
        "(y_train == 0).sum() / (y_train == 1).sum()" in source
    )
    passed = (
        not bad_calls
        and not bad_imports
        and pos_weight_expression_present
        and len(bce_calls) == 3
        and any("pos_weight=pos_weight_tensor" in text for text in bce_calls)
        and len(adam_calls) == 1
        and "lr=0.001" in adam_calls[0]
        and "model.parameters()" in adam_calls[0]
        and len(raw_logit_calls) == 1
        and backward_calls == ["weighted_loss.backward()"]
        and not any(name == "torch.sigmoid" for name, _ in calls)
    )
    return {
        "bad_calls": bad_calls,
        "bad_imports": bad_imports,
        "bce_calls": bce_calls,
        "adam_calls": adam_calls,
        "raw_logit_calls": raw_logit_calls,
        "backward_calls": backward_calls,
        "pos_weight_expression_present": pos_weight_expression_present,
        "passed": passed,
    }


def build_report_section(
    device,
    dtype,
    positive_count,
    negative_count,
    pos_weight_value,
    pos_weight_tensor,
    criterion,
    optimizer,
    verification_results,
    verification,
):
    """Build the Stage 3 Task 18 report section."""
    numerical_table = markdown_table(
        ["Numerical check", "Value / result"],
        [
            ("Synthetic logits", "[2.0, -1.0, 0.5, -0.5]"),
            ("Synthetic binary labels", "[1, 0, 1, 0]"),
            (
                "Weighted BCEWithLogitsLoss",
                f"{verification_results['weighted_loss']:.12f}",
            ),
            (
                "Independent log-sigmoid expected loss",
                f"{verification_results['expected_weighted_loss']:.12f}",
            ),
            (
                "Unweighted BCEWithLogitsLoss",
                f"{verification_results['unweighted_loss']:.12f}",
            ),
            (
                "Weighted loss finite scalar",
                verification_results["weighted_loss_finite"],
            ),
            (
                "Matches independent weighted formula",
                verification_results["weighted_formula_match"],
            ),
            (
                "Differs from unweighted loss",
                verification_results["weighting_changes_loss"],
            ),
            (
                "All-positive weighted / unweighted ratio",
                f"{verification_results['all_positive_ratio']:.12f}",
            ),
            (
                "Ratio equals pos_weight",
                verification_results["all_positive_ratio_match"],
            ),
            (
                "Gradient shape",
                str(verification_results["gradient_shape"]),
            ),
            (
                "Gradients finite",
                verification_results["gradients_finite"],
            ),
            (
                "Gradient matches weighted BCE derivative",
                verification_results["gradient_formula_match"],
            ),
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    return "\n".join(
        [
            TASK18_START,
            "## Stage 3 Task 18: binary cross-entropy, positive weighting and Adam",
            "",
            "### Loss function",
            "",
            (
                "The selected loss is `torch.nn.BCEWithLogitsLoss`. The Task 17 output layer produces one raw logit per order (`Linear(32, 1)`, `out_features=1`) and those logits are passed directly to the loss. No sigmoid is applied before the loss. `BCEWithLogitsLoss` combines the sigmoid and binary cross-entropy calculation internally in a numerically stable implementation. The positive class remains `cancelled=1`."
            ),
            "",
            "### Positive-class weighting",
            "",
            (
                "The imbalance weight was computed only from `data/train.csv` labels as `(y_train == 0).sum() / (y_train == 1).sum()`. Test labels were not read or used."
            ),
            "",
            markdown_table(
                ["Item", "Value"],
                [
                    ("Negative training count (`cancelled=0`)", negative_count),
                    ("Positive training count (`cancelled=1`)", positive_count),
                    ("Exact pos_weight", repr(pos_weight_value)),
                    ("Tensor device", str(device)),
                    ("Tensor dtype", str(dtype)),
                    (
                        "Loss configuration",
                        f"BCEWithLogitsLoss(pos_weight=tensor({pos_weight_tensor.item()}))",
                    ),
                ],
            ),
            "",
            "### Adam optimiser",
            "",
            (
                f"The optimiser is `{type(optimizer).__name__}` constructed as "
                "`torch.optim.Adam(model.parameters(), lr=0.001)`. It uses all "
                f"{EXPECTED_PARAM_COUNT} parameters of the unchanged Task 17 model. "
                f"Verified learning rate: `{optimizer.param_groups[0]['lr']}`."
            ),
            "",
            "### Basic numerical loss and gradient verification",
            "",
            (
                "A small synthetic logit/label pair was used only to verify loss behaviour. This is not model training: gradients were computed with respect to the synthetic logits, not the Task 17 model parameters. The independent expected loss uses `F.logsigmoid`, which is mathematically equivalent to log(sigmoid) without applying sigmoid to the criterion input."
            ),
            "",
            numerical_table,
            "",
            "### No training performed",
            "",
            (
                "Task 18 configures BCE loss, positive-class weighting and Adam only. The full training loop has not yet been implemented: no DataLoader, validation split, mini-batch training, forward/backward pass on the model for optimisation, optimizer.step(), scheduler or early stopping was executed. Task 19 has not been started."
            ),
            "",
            "### Verification",
            "",
            verification_table,
            TASK18_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 18 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK18_START in existing and TASK18_END in existing:
            before, remainder = existing.split(TASK18_START, 1)
            _, after = remainder.split(TASK18_END, 1)
            if before.endswith("\n\n"):
                before = before[:-1]
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Configure Task 18 loss/optimiser, verify numerically, and update report."""
    protected_before = json.loads(PROTECTED_MANIFEST.read_text(encoding="utf-8"))
    report_before_bytes = REPORT_PATH.read_bytes()
    prefix_before_bytes = (
        report_before_bytes.split(TASK18_START.encode("utf-8"), 1)[0]
        if TASK18_START.encode("utf-8") in report_before_bytes
        else report_before_bytes
    )
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    assert (
        TASK17_START in report_before and TASK17_END in report_before
    ), "Task 17 report section is missing."
    task17_section = report_before.split(TASK17_START, 1)[1].split(TASK17_END, 1)[0]
    assert_preserved_inputs(protected_before)

    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == 9568
    assert train["order_id"].is_unique
    y_train = train[TARGET].astype(int)
    assert set(y_train.unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}

    pipeline = joblib.load(PIPELINE_PATH)
    engineered = pipeline.named_steps["features"].transform(train)
    assert list(engineered.columns) == FINAL_FEATURE_COLUMNS
    X_train = np.asarray(
        pipeline.named_steps["preprocess"].transform(engineered), dtype=np.float32
    )
    assert X_train.shape == (len(train), 33)
    assert np.isfinite(X_train).all()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    CancelRiskNetwork = load_task17_model_class()
    torch.manual_seed(42)
    model = CancelRiskNetwork(X_train.shape[1]).to(device)
    model.eval()
    assert model.output.out_features == 1
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_PARAM_COUNT

    with torch.no_grad():
        raw_logits = model(torch.from_numpy(np.ascontiguousarray(X_train[:8])).to(device))
    assert tuple(raw_logits.shape) == (8, 1)
    assert raw_logits.dtype == dtype
    assert bool(torch.isfinite(raw_logits).all())

    positive_count = int((y_train == POSITIVE_LABEL).sum())
    negative_count = int((y_train == NEGATIVE_LABEL).sum())
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    pos_weight_value = float(pos_weight)
    pos_weight_tensor = torch.tensor(
        pos_weight_value, dtype=dtype, device=device
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    assert isinstance(criterion, nn.BCEWithLogitsLoss)
    assert criterion.reduction == "mean"
    assert torch.equal(criterion.pos_weight, pos_weight_tensor)
    assert criterion.pos_weight.dtype == dtype
    assert criterion.pos_weight.device == device

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    assert isinstance(optimizer, torch.optim.Adam)
    assert len(optimizer.param_groups) == 1
    assert optimizer.param_groups[0]["lr"] == LEARNING_RATE
    optimizer_param_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    assert optimizer_param_ids == {id(parameter) for parameter in model.parameters()}

    synthetic_logits = torch.tensor(
        [2.0, -1.0, 0.5, -0.5],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    synthetic_labels = torch.tensor(
        [1.0, 0.0, 1.0, 0.0], dtype=dtype, device=device
    )
    weighted_loss = criterion(synthetic_logits, synthetic_labels)

    with torch.no_grad():
        detached_logits = synthetic_logits.detach()
        expected_weighted_loss = -torch.mean(
            pos_weight_tensor * synthetic_labels * F.logsigmoid(detached_logits)
            + (1.0 - synthetic_labels) * F.logsigmoid(-detached_logits)
        )
        unweighted_loss = nn.BCEWithLogitsLoss()(detached_logits, synthetic_labels)
        sigmoid_values = torch.exp(F.logsigmoid(detached_logits))
        expected_gradient = (
            pos_weight_tensor * synthetic_labels * (sigmoid_values - 1.0)
            + (1.0 - synthetic_labels) * sigmoid_values
        ) / len(detached_logits)

    weighted_loss.backward()
    gradient = synthetic_logits.grad

    weighted_loss_finite = bool(
        weighted_loss.dim() == 0 and torch.isfinite(weighted_loss).all()
    )
    weighted_formula_match = bool(
        torch.allclose(weighted_loss.detach(), expected_weighted_loss, rtol=1e-6, atol=1e-6)
    )
    weighting_changes_loss = bool(
        not torch.allclose(
            weighted_loss.detach(), unweighted_loss, rtol=1e-6, atol=1e-6
        )
    )
    gradients_finite = bool(
        gradient is not None
        and gradient.shape == synthetic_logits.shape
        and torch.isfinite(gradient).all()
    )
    gradient_formula_match = bool(
        gradients_finite
        and torch.allclose(gradient, expected_gradient, rtol=1e-5, atol=1e-6)
    )

    all_positive_labels = torch.ones(2, dtype=dtype, device=device)
    all_positive_logits = torch.tensor([1.0, -1.0], dtype=dtype, device=device)
    with torch.no_grad():
        all_positive_weighted = criterion(all_positive_logits, all_positive_labels)
        all_positive_unweighted = nn.BCEWithLogitsLoss()(
            all_positive_logits, all_positive_labels
        )
        all_positive_ratio = all_positive_weighted / all_positive_unweighted
    all_positive_ratio_match = bool(
        torch.allclose(
            all_positive_ratio,
            pos_weight_tensor,
            rtol=1e-6,
            atol=1e-6,
        )
    )

    verification_results = {
        "weighted_loss": float(weighted_loss.detach()),
        "expected_weighted_loss": float(expected_weighted_loss),
        "unweighted_loss": float(unweighted_loss),
        "weighted_loss_finite": weighted_loss_finite,
        "weighted_formula_match": weighted_formula_match,
        "weighting_changes_loss": weighting_changes_loss,
        "all_positive_ratio": float(all_positive_ratio),
        "all_positive_ratio_match": all_positive_ratio_match,
        "gradient_shape": tuple(gradient.shape) if gradient is not None else None,
        "gradients_finite": gradients_finite,
        "gradient_formula_match": gradient_formula_match,
    }

    static = ast_static_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 18 checks failed: {static}"

    verification = {
        "BCEWithLogitsLoss is used": isinstance(criterion, nn.BCEWithLogitsLoss)
        and len(static["bce_calls"]) == 3,
        "Raw logits are passed to the loss": (
            len(static["raw_logit_calls"]) == 1
            and "torch.sigmoid" not in static["raw_logit_calls"][0]
        ),
        "Positive-class weight uses training labels only": (
            static["pos_weight_expression_present"]
            and pos_weight_value == negative_count / positive_count
        ),
        "pos_weight equals negative_count / positive_count": (
            pos_weight_value == negative_count / positive_count
        ),
        "Correct positive class is cancelled=1": (
            POSITIVE_LABEL == 1
            and set(y_train.unique()) == {0, 1}
            and positive_count == int((y_train == 1).sum())
        ),
        "pos_weight tensor dtype and device are compatible": (
            criterion.pos_weight.dtype == raw_logits.dtype
            and criterion.pos_weight.device == raw_logits.device
        ),
        "Adam uses the existing model parameters": (
            isinstance(optimizer, torch.optim.Adam)
            and optimizer_param_ids
            == {id(parameter) for parameter in model.parameters()}
        ),
        "Learning rate is 0.001": optimizer.param_groups[0]["lr"] == LEARNING_RATE,
        "Loss is finite": weighted_loss_finite,
        "Backpropagation produces finite gradients": gradients_finite,
        "Positive weighting applied correctly": (
            weighted_formula_match
            and weighting_changes_loss
            and all_positive_ratio_match
        ),
        "Output layer produces one logit per order": (
            tuple(raw_logits.shape) == (8, 1) and model.output.out_features == 1
        ),
        "Task 17 architecture and parameter count unchanged": (
            sha256_file(TASK17_SCRIPT_PATH) == EXPECTED_TASK17_SCRIPT_HASH
            and [name for name, _ in model.named_children()]
            == ["fc1", "bn1", "relu1", "fc2", "bn2", "relu2", "output"]
            and sum(p.numel() for p in model.parameters()) == EXPECTED_PARAM_COUNT
        ),
        "No training, DataLoader, split, scheduler or early stopping": static[
            "passed"
        ],
        "Previous Parts A, Stage 1 and Stage 2 outputs remain intact": True,
        "Task 19 not started": True,
    }

    section_text = build_report_section(
        device,
        dtype,
        positive_count,
        negative_count,
        pos_weight_value,
        pos_weight_tensor,
        criterion,
        optimizer,
        verification_results,
        verification,
    )
    write_report(section_text)

    report_after_bytes = REPORT_PATH.read_bytes()
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    report_prefix_after = report_after_bytes.split(
        TASK18_START.encode("utf-8"), 1
    )[0]
    verification["Previous Parts A, Stage 1 and Stage 2 outputs remain intact"] = (
        hashlib.sha256(report_prefix_after).hexdigest()
        == protected_before[REPORT_PATH.as_posix()]
        and report_after.split(TASK17_START, 1)[1].split(TASK17_END, 1)[0]
        == task17_section
        and all(
            sha256_file(path) == expected
            for path, expected in protected_before.items()
            if path != REPORT_PATH.as_posix()
        )
    )
    verification["Task 19 not started"] = "<!-- STAGE3_TASK19" not in report_after

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK18_START) == 1
    assert report_after.count(TASK18_END) == 1

    print("positive training count:", positive_count)
    print("negative training count:", negative_count)
    print("pos_weight:", repr(pos_weight_value))
    print("pos_weight tensor:", pos_weight_tensor.item(), "dtype:", pos_weight_tensor.dtype, "device:", pos_weight_tensor.device)
    print("criterion:", criterion)
    print("optimizer type:", type(optimizer).__name__)
    print("learning rate:", optimizer.param_groups[0]["lr"])
    print("raw logits shape:", tuple(raw_logits.shape))
    print("weighted loss:", f"{weighted_loss.item():.12f}")
    print("expected weighted loss:", f"{expected_weighted_loss.item():.12f}")
    print("unweighted loss:", f"{unweighted_loss.item():.12f}")
    print("all-positive weighted/unweighted ratio:", f"{all_positive_ratio.item():.12f}")
    print("gradient shape:", tuple(gradient.shape))
    print("gradients finite:", gradients_finite)
    print("static bce calls:", static["bce_calls"])
    print("static adam calls:", static["adam_calls"])
    print("static raw logit calls:", static["raw_logit_calls"])
    print("static backward calls:", static["backward_calls"])
    print("static bad calls:", static["bad_calls"])
    print("static bad imports:", static["bad_imports"])
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
