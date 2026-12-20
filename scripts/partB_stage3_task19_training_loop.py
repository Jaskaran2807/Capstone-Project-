"""Part B Stage 3 Task 19: mini-batch training loop and validation.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage3_task19_training_loop.py

This script reuses the fitted Stage 2 preprocessing, the Task 17 model and the
Task 18 loss/optimiser configuration. It creates a stratified 80/20 split of the
original Part A training data, creates mini-batch DataLoaders, implements
reusable training and validation functions, and runs a one-epoch smoke test.

Task 20 items are intentionally absent: no learning-rate scheduler, no early
stopping, no 60-epoch cap, no final checkpoint, no Part A test-set evaluation
and no comparison against the Stage 2 model.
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
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.features import EXCLUDED_SOURCE_COLUMNS, FINAL_FEATURE_COLUMNS

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
PIPELINE_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_JSON_PATH = Path("models/cancel_threshold.json")
TASK17_SCRIPT_PATH = Path("scripts/partB_stage3_task17_define_network.py")
TASK18_SCRIPT_PATH = Path("scripts/partB_stage3_task18_loss_optimizer.py")
REPORT_PATH = Path("reports/partB_neural_challenger.md")
FINAL_CHECKPOINT_PATH = Path("models/cancel_mlp.pt")
PROTECTED_MANIFEST = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\task19_protected_before.json"
)

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
BATCH_SIZE = 256
LEARNING_RATE = 0.001
EXPECTED_PARAM_COUNT = 4481
EXPECTED_INPUT_COUNT = 33
EXPECTED_PIPELINE_HASH = (
    "0407bf7efe49f25f28916c1b03d1348a77c147ccc8f8f3ec043bc674b168df77"
)
EXPECTED_THRESHOLD_HASH = (
    "a63b83aa4f4f5858ef4399ca7d279896741613d0f63af32d85d4975c601ebc57"
)

TASK17_START = "<!-- STAGE3_TASK17_START -->"
TASK17_END = "<!-- STAGE3_TASK17_END -->"
TASK18_START = "<!-- STAGE3_TASK18_START -->"
TASK18_END = "<!-- STAGE3_TASK18_END -->"
TASK19_START = "<!-- STAGE3_TASK19_START -->"
TASK19_END = "<!-- STAGE3_TASK19_END -->"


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


def call_keyword_values(node):
    """Return call keyword values as literal values where possible."""
    result = {}
    for keyword in node.keywords:
        if keyword.arg is None:
            continue
        try:
            result[keyword.arg] = ast.literal_eval(keyword.value)
        except (ValueError, TypeError, SyntaxError):
            result[keyword.arg] = ast.unparse(keyword.value)
    return result


def find_function(tree, name):
    """Find a function definition by name in an AST."""
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def ordered_function_calls(function_node):
    """Return (dotted name, source text, node) for calls in source order."""
    calls = [
        node for node in ast.walk(function_node) if isinstance(node, ast.Call)
    ]
    calls.sort(key=lambda node: (node.lineno, node.col_offset))
    return [(dotted_call_name(node), ast.unparse(node), node) for node in calls]


def ast_static_checks(source):
    """Statically verify Task 19 scope, API use and step ordering."""
    tree = ast.parse(source)
    all_calls = []
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            all_calls.append((dotted_call_name(node), ast.unparse(node), node))
        elif isinstance(node, ast.Import):
            imports.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            imports.extend(f"{module}.{alias.name}" for alias in node.names)

    train_fn = find_function(tree, "train_one_epoch")
    eval_fn = find_function(tree, "evaluate_validation")
    run_fn = find_function(tree, "run_training")
    train_calls = ordered_function_calls(train_fn)
    eval_calls = ordered_function_calls(eval_fn)
    run_calls = ordered_function_calls(run_fn)

    expected_steps = [
        "optimizer.zero_grad()",
        "model(features)",
        "criterion(logits, labels)",
        "loss.backward()",
        "optimizer.step()",
    ]
    train_step_texts = [
        text
        for _, text, _ in train_calls
        if text in expected_steps
    ]
    train_steps_exact = train_step_texts == expected_steps

    split_nodes = [
        node for name, _, node in all_calls if name == "train_test_split"
    ]
    split_details = []
    for node in split_nodes:
        split_details.append(
            {
                "args": [ast.unparse(arg) for arg in node.args],
                "kwargs": call_keyword_values(node),
                "source": ast.unparse(node),
            }
        )
    split_exact = (
        len(split_details) == 1
        and split_details[0]["args"] == ["X", "y"]
        and split_details[0]["kwargs"].get("test_size") == 0.2
        and split_details[0]["kwargs"].get("random_state") == 42
        and split_details[0]["kwargs"].get("stratify") == "y"
        and "test_size=0.20" in source
    )

    data_loader_details = []
    for name, _, node in all_calls:
        if name == "DataLoader":
            data_loader_details.append(call_keyword_values(node))
    data_loaders_exact = (
        len(data_loader_details) == 2
        and data_loader_details[0].get("batch_size") == BATCH_SIZE
        and data_loader_details[0].get("shuffle") is True
        and data_loader_details[1].get("batch_size") == BATCH_SIZE
        and data_loader_details[1].get("shuffle") is False
    )

    no_grad_withs = [
        node
        for node in ast.walk(eval_fn)
        if isinstance(node, ast.With)
        and any(
            dotted_call_name(item.context_expr) == "torch.no_grad"
            for item in node.items
        )
    ]
    no_grad_calls = []
    for with_node in no_grad_withs:
        for node in ast.walk(with_node):
            if isinstance(node, ast.Call):
                no_grad_calls.append((dotted_call_name(node), ast.unparse(node)))
    eval_texts = [text for _, text, _ in eval_calls]
    no_grad_texts = [text for _, text in no_grad_calls]
    evaluation_exact = (
        "model.eval()" in eval_texts
        and len(no_grad_withs) == 1
        and "model(features)" in no_grad_texts
        and "criterion(logits, labels)" in no_grad_texts
        and "torch.sigmoid(logits)" in no_grad_texts
        and any(text.startswith("average_precision_score(") for text in eval_texts)
    )

    run_texts = [text for _, text, _ in run_calls]
    train_index = next(
        (index for index, text in enumerate(run_texts) if text.startswith("train_one_epoch(")),
        -1,
    )
    eval_index = next(
        (
            index
            for index, text in enumerate(run_texts)
            if text.startswith("evaluate_validation(")
        ),
        -1,
    )
    restore_index = next(
        (index for index, text in enumerate(run_texts) if text == "model.train()"),
        -1,
    )
    restore_exact = 0 <= train_index < eval_index < restore_index

    forbidden_call_names = {
        "fit",
        "fit_transform",
        "ReduceLROnPlateau",
        "CosineAnnealingLR",
        "EarlyStopping",
        "scheduler.step",
        "torch.save",
    }
    bad_calls = sorted(
        {
            text
            for name, text, _ in all_calls
            if name in forbidden_call_names or name.split(".")[-1] in forbidden_call_names
        }
    )
    forbidden_import_roots = {"torch.optim.lr_scheduler", "torch.utils.data.random_split"}
    bad_imports = sorted(
        {
            name
            for name in imports
            if any(
                name == root or name.startswith(root + ".")
                for root in forbidden_import_roots
            )
        }
    )

    bce_calls = [
        text
        for name, text, _ in all_calls
        if name == "nn.BCEWithLogitsLoss"
    ]
    adam_calls = [
        text for name, text, _ in all_calls if name == "torch.optim.Adam"
    ]
    raw_logit_calls = [
        text
        for name, text, _ in all_calls
        if name == "criterion" and text == "criterion(logits, labels)"
    ]
    pos_weight_expression_present = (
        "(y_train_nn == 0).sum() / (y_train_nn == 1).sum()" in source
    )

    subscript_texts = [
        ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Subscript)
    ]
    name_ids = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    test_labels_not_used = (
        "y_test" not in name_ids
        and "y_val_test" not in name_ids
        and not any("cancelled" in text and "test" in text for text in subscript_texts)
    )

    passed = (
        train_steps_exact
        and split_exact
        and data_loaders_exact
        and evaluation_exact
        and restore_exact
        and not bad_calls
        and not bad_imports
        and len(bce_calls) == 1
        and "pos_weight=pos_weight_tensor" in bce_calls[0]
        and len(adam_calls) == 1
        and adam_calls[0] == "torch.optim.Adam(model.parameters(), lr=0.001)"
        and len(raw_logit_calls) == 2
        and pos_weight_expression_present
        and test_labels_not_used
    )
    return {
        "passed": passed,
        "train_steps": train_step_texts,
        "train_steps_exact": train_steps_exact,
        "split_details": split_details,
        "split_exact": split_exact,
        "data_loader_details": data_loader_details,
        "data_loaders_exact": data_loaders_exact,
        "evaluation_exact": evaluation_exact,
        "restore_exact": restore_exact,
        "bad_calls": bad_calls,
        "bad_imports": bad_imports,
        "bce_calls": bce_calls,
        "adam_calls": adam_calls,
        "raw_logit_calls": raw_logit_calls,
        "pos_weight_expression_present": pos_weight_expression_present,
        "test_labels_not_used": test_labels_not_used,
    }


def load_task17_model_class():
    """Load the unchanged Task 17 nn.Module class from its script."""
    spec = importlib.util.spec_from_file_location(
        "partB_stage3_task17_define_network", TASK17_SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CancelRiskNetwork


def assert_source_artifacts(manifest):
    """Confirm Task 17, Task 18, preprocessing and previous files are intact."""
    assert sha256_file(TASK17_SCRIPT_PATH) == manifest[TASK17_SCRIPT_PATH.as_posix()]
    assert sha256_file(TASK18_SCRIPT_PATH) == manifest[TASK18_SCRIPT_PATH.as_posix()]
    assert sha256_file(PIPELINE_PATH) == manifest[PIPELINE_PATH.as_posix()]
    assert sha256_file(PIPELINE_PATH) == EXPECTED_PIPELINE_HASH
    assert sha256_file(THRESHOLD_JSON_PATH) == manifest[THRESHOLD_JSON_PATH.as_posix()]
    assert sha256_file(THRESHOLD_JSON_PATH) == EXPECTED_THRESHOLD_HASH
    assert sha256_file(TRAIN_PATH) == manifest[TRAIN_PATH.as_posix()]
    assert sha256_file(TEST_PATH) == manifest[TEST_PATH.as_posix()]

    threshold_payload = json.loads(
        THRESHOLD_JSON_PATH.read_text(encoding="utf-8")
    )
    assert threshold_payload["selected_threshold"] == 0.1
    assert threshold_payload["selected_model"] == "Logistic Regression (default)"


def make_tensor_dataset(features, labels):
    """Convert dense finite NumPy arrays to a TensorDataset of float32 tensors."""
    features_array = np.ascontiguousarray(features, dtype=np.float32)
    labels_array = np.ascontiguousarray(labels, dtype=np.float32).reshape(-1, 1)
    assert np.isfinite(features_array).all()
    assert np.isfinite(labels_array).all()
    return TensorDataset(
        torch.tensor(features_array, dtype=torch.float32),
        torch.tensor(labels_array, dtype=torch.float32),
    )


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train for one epoch using the five required steps in exact order."""
    model.train()
    total_loss = 0.0
    sample_count = 0

    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        # 1. Zero the gradients.
        optimizer.zero_grad()
        # 2. Forward pass with raw model logits.
        logits = model(features)
        # 3. Calculate BCEWithLogitsLoss.
        loss = criterion(logits, labels)
        # 4. Backward pass.
        loss.backward()
        # 5. Optimiser step.
        optimizer.step()

        batch_size = features.size(0)
        total_loss += float(loss.item()) * batch_size
        sample_count += batch_size

    return total_loss / sample_count


def evaluate_validation(model, loader, criterion, device):
    """Evaluate validation loss and PR-AUC without gradient tracking."""
    model.eval()
    gradients_before = [
        None if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in model.parameters()
    ]

    total_loss = 0.0
    sample_count = 0
    probability_batches = []
    label_batches = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            labels = labels.to(device)

            logits = model(features)
            loss = criterion(logits, labels)
            probabilities = torch.sigmoid(logits)

            batch_size = features.size(0)
            total_loss += float(loss.item()) * batch_size
            sample_count += batch_size
            probability_batches.append(probabilities.detach().cpu().numpy().reshape(-1))
            label_batches.append(labels.detach().cpu().numpy().reshape(-1))

    gradients_after = [
        None if parameter.grad is None else parameter.grad.detach().clone()
        for parameter in model.parameters()
    ]
    gradients_unchanged = True
    for before, after in zip(gradients_before, gradients_after):
        if before is None and after is None:
            continue
        if before is None or after is None or not torch.equal(before, after):
            gradients_unchanged = False
            break

    validation_probabilities = np.concatenate(probability_batches)
    validation_labels = np.concatenate(label_batches)
    validation_pr_auc = float(
        average_precision_score(validation_labels, validation_probabilities)
    )
    return {
        "loss": total_loss / sample_count,
        "pr_auc": validation_pr_auc,
        "probabilities": validation_probabilities,
        "labels": validation_labels,
        "gradients_unchanged": gradients_unchanged,
    }


def run_training(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    """Run reusable train/validation epochs; no scheduler or early stopping."""
    history = []
    for _ in range(epochs):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        validation = evaluate_validation(model, val_loader, criterion, device)
        # Restore training mode before the next epoch.
        model.train()
        history.append(
            {
                "train_loss": train_loss,
                "validation_loss": validation["loss"],
                "validation_pr_auc": validation["pr_auc"],
                "validation_probabilities": validation["probabilities"],
                "validation_labels": validation["labels"],
                "validation_gradients_unchanged": validation["gradients_unchanged"],
            }
        )
    return history


def build_report_section(
    environment,
    split_summary,
    loader_summary,
    pos_weight_value,
    pos_weight_tensor,
    smoke_result,
    verification,
    static,
):
    """Build the Stage 3 Task 19 report section."""
    split_table = markdown_table(
        ["Split", "Samples", "Positive (cancelled=1)", "Negative (cancelled=0)", "Positive fraction"],
        [
            (
                "Neural training (80%)",
                split_summary["train_count"],
                split_summary["train_positive_count"],
                split_summary["train_negative_count"],
                f"{split_summary['train_positive_fraction']:.6f}",
            ),
            (
                "Neural validation (20%)",
                split_summary["validation_count"],
                split_summary["validation_positive_count"],
                split_summary["validation_negative_count"],
                f"{split_summary['validation_positive_fraction']:.6f}",
            ),
            (
                "Original Part A training",
                split_summary["full_count"],
                split_summary["full_positive_count"],
                split_summary["full_negative_count"],
                f"{split_summary['full_positive_fraction']:.6f}",
            ),
        ],
    )
    loader_table = markdown_table(
        ["DataLoader", "batch_size", "Shuffle", "Sampler verified", "Batches", "Samples"],
        [
            (
                "Training",
                loader_summary["train_batch_size"],
                loader_summary["train_shuffle"],
                loader_summary["train_sampler"],
                loader_summary["train_batches"],
                loader_summary["train_count"],
            ),
            (
                "Validation",
                loader_summary["validation_batch_size"],
                loader_summary["validation_shuffle"],
                loader_summary["validation_sampler"],
                loader_summary["validation_batches"],
                loader_summary["validation_count"],
            ),
        ],
    )
    smoke_table = markdown_table(
        ["Smoke-test metric", "Value"],
        [
            ("Epochs executed", 1),
            ("Training loss", f"{smoke_result['train_loss']:.12f}"),
            ("Validation loss", f"{smoke_result['validation_loss']:.12f}"),
            ("Validation PR-AUC", f"{smoke_result['validation_pr_auc']:.12f}"),
            ("Training loss finite", smoke_result["train_loss_finite"]),
            ("Validation loss finite", smoke_result["validation_loss_finite"]),
            ("Validation probabilities finite", smoke_result["probabilities_finite"]),
            ("Validation probabilities in [0, 1]", smoke_result["probabilities_in_range"]),
            ("Validation PR-AUC finite", smoke_result["pr_auc_finite"]),
            (
                "Validation parameter gradients unchanged",
                smoke_result["validation_gradients_unchanged"],
            ),
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    step_block = "\n".join(
        [
            "```python",
            "optimizer.zero_grad()",
            "logits = model(features)",
            "loss = criterion(logits, labels)",
            "loss.backward()",
            "optimizer.step()",
            "```",
        ]
    )

    return "\n".join(
        [
            TASK19_START,
            "## Stage 3 Task 19: mini-batch training loop",
            "",
            "### Reused preprocessing and data",
            "",
            (
                "The fitted Stage 2 artefact `models/cancel_pipeline.joblib` was loaded unchanged. "
                "Only its fitted `features` and `preprocess` steps were used with `transform`; no "
                "preprocessor was fitted again. The 240-entry restaurant-frequency dictionary was "
                "computed from `data/train.csv` only. The leak-free final columns were preserved, and "
                "`refund_issued` and `delivery_time_min` remained excluded. Training and test features "
                "were converted to dense NumPy arrays and checked as finite. The original Part A test "
                "set was transformed only for this verification and was not used for training, validation "
                "or model selection."
            ),
            "",
            markdown_table(
                ["Item", "Value"],
                [
                    ("Transformed training matrix", str(environment["train_transform_shape"])),
                    ("Transformed test matrix", str(environment["test_transform_shape"])),
                    ("Input features", EXPECTED_INPUT_COUNT),
                    ("Trainable parameters", environment["parameter_count"]),
                    ("PyTorch", environment["torch"]),
                    ("Device", str(environment["device"])),
                ],
            ),
            "",
            "### Stratified validation split",
            "",
            (
                "The split used only the original Part A training data: "
                "`train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)`. "
                f"Positive-class proportion difference between neural training and validation: "
                f"{split_summary['proportion_difference']:.6f}; reasonably preserved: "
                f"{split_summary['proportions_preserved']}."
            ),
            "",
            split_table,
            "",
            "### DataLoaders",
            "",
            loader_table,
            "",
            f"Training shuffle uses `RandomSampler` with generator seed {loader_summary['generator_seed']}; validation uses `SequentialSampler`.",
            "",
            "### Training loop",
            "",
            "The reusable `train_one_epoch` function puts the model in training mode and performs the five required steps for every batch in exactly this order:",
            "",
            step_block,
            "",
            (
                "Raw logits are passed directly to `torch.nn.BCEWithLogitsLoss`; no sigmoid is applied before the loss. "
                f"The positive class remains `cancelled=1`, and the positive-class weight is recalculated only from neural training labels: "
                f"`(y_train_nn == 0).sum() / (y_train_nn == 1).sum()` = `{repr(pos_weight_value)}`. "
                f"The tensor value passed to the loss is `{pos_weight_tensor.item()}` with dtype `{pos_weight_tensor.dtype}` on `{pos_weight_tensor.device}`. "
                "The optimiser is `torch.optim.Adam(model.parameters(), lr=0.001)` and uses all model parameters. "
                "The architecture and Kaiming initialisation were not changed."
            ),
            "",
            "### Validation evaluation",
            "",
            (
                "The reusable `evaluate_validation` function calls `model.eval()` and runs validation inside "
                "`with torch.no_grad():`. It computes weighted validation loss from raw logits, converts output "
                "logits to probabilities with `torch.sigmoid`, and calculates precision-recall AUC with "
                "`sklearn.metrics.average_precision_score` using the positive-class probabilities. "
                "`run_training` restores training mode with `model.train()` before the next epoch. "
                f"Validation parameter gradients were unchanged: {smoke_result['validation_gradients_unchanged']}."
            ),
            "",
            "### One-epoch smoke test",
            "",
            (
                "The functions above were executed for exactly one epoch as a controlled smoke test. "
                "This is not the final trained neural challenger. No checkpoint was saved, no Part A test "
                "data was used, no scheduler or early stopping was implemented, and the Task 20 comparison "
                "against the Stage 2 model was not started."
            ),
            "",
            smoke_table,
            "",
            "### Scope reserved for Task 20",
            "",
            (
                "The learning-rate scheduler, early stopping with patience 8, the 60-epoch cap, per-epoch "
                "report table, and final `models/cancel_mlp.pt` checkpoint are explicitly reserved for Task 20 "
                "and have not been implemented."
            ),
            "",
            "### Verification",
            "",
            verification_table,
            "",
            f"Static AST verification passed: {static['passed']}.",
            TASK19_END,
        ]
    )


def write_report(section_text):
    """Append or replace only the Task 19 marked report section."""
    if not REPORT_PATH.exists():
        REPORT_PATH.write_text(section_text + "\n", encoding="utf-8")
        return

    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK19_START in existing and TASK19_END in existing:
        before, remainder = existing.split(TASK19_START, 1)
        _, after = remainder.split(TASK19_END, 1)
        after = after.lstrip("\n")
        updated = before + section_text + "\n" + (after if after else "")
    elif existing.endswith("\n"):
        updated = existing + section_text + "\n"
    else:
        updated = existing + "\n\n" + section_text + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Configure Task 19 components, run a smoke test, verify and report."""
    manifest = json.loads(PROTECTED_MANIFEST.read_text(encoding="utf-8"))
    original_report_bytes = REPORT_PATH.read_bytes()
    original_report_text = original_report_bytes.decode("utf-8")
    assert TASK17_START in original_report_text and TASK17_END in original_report_text
    assert TASK18_START in original_report_text and TASK18_END in original_report_text
    task17_section_before = original_report_text.split(TASK17_START, 1)[1].split(
        TASK17_END, 1
    )[0]
    task18_section_before = original_report_text.split(TASK18_START, 1)[1].split(
        TASK18_END, 1
    )[0]
    assert_source_artifacts(manifest)

    source_text = Path(__file__).read_text(encoding="utf-8")
    static = ast_static_checks(source_text)
    assert static["passed"], f"Static Task 19 checks failed: {static}"

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568
    assert len(test) == 2392
    assert train["order_id"].is_unique
    assert len(set(train["order_id"]) & set(test["order_id"])) == 0

    pipeline = joblib.load(PIPELINE_PATH)
    assert [name for name, _ in pipeline.steps] == ["features", "preprocess", "model"]
    assert hasattr(pipeline.named_steps["preprocess"], "named_transformers_")
    expected_frequencies = train["restaurant_id"].value_counts().to_dict()
    assert pipeline.named_steps["features"].kw_args["freq_counts"] == expected_frequencies

    engineered_train = pipeline.named_steps["features"].transform(train)
    engineered_test = pipeline.named_steps["features"].transform(test)
    assert list(engineered_train.columns) == FINAL_FEATURE_COLUMNS
    assert list(engineered_test.columns) == FINAL_FEATURE_COLUMNS
    assert not any(
        column in list(engineered_train.columns)
        for column in ("refund_issued", "delivery_time_min")
    )
    assert all(
        column in EXCLUDED_SOURCE_COLUMNS
        for column in ("refund_issued", "delivery_time_min")
    )

    X = np.asarray(
        pipeline.named_steps["preprocess"].transform(engineered_train),
        dtype=np.float32,
    )
    X_test_transform = np.asarray(
        pipeline.named_steps["preprocess"].transform(engineered_test),
        dtype=np.float32,
    )
    assert X.shape == (len(train), EXPECTED_INPUT_COUNT)
    assert X_test_transform.shape == (len(test), EXPECTED_INPUT_COUNT)
    assert np.isfinite(X).all() and np.isfinite(X_test_transform).all()

    y = train[TARGET].to_numpy(dtype=np.int64)
    assert set(np.unique(y)) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    X_train_nn, X_val_nn, y_train_nn, y_val_nn = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    train_count = int(len(y_train_nn))
    validation_count = int(len(y_val_nn))
    train_positive_count = int((y_train_nn == POSITIVE_LABEL).sum())
    train_negative_count = int((y_train_nn == NEGATIVE_LABEL).sum())
    validation_positive_count = int((y_val_nn == POSITIVE_LABEL).sum())
    validation_negative_count = int((y_val_nn == NEGATIVE_LABEL).sum())
    full_positive_count = int((y == POSITIVE_LABEL).sum())
    full_negative_count = int((y == NEGATIVE_LABEL).sum())

    assert train_count + validation_count == len(train)
    assert (
        train_positive_count + validation_positive_count == full_positive_count
        and train_negative_count + validation_negative_count == full_negative_count
    )
    train_positive_fraction = train_positive_count / train_count
    validation_positive_fraction = validation_positive_count / validation_count
    full_positive_fraction = full_positive_count / len(y)
    proportion_difference = abs(train_positive_fraction - validation_positive_fraction)
    proportions_preserved = bool(proportion_difference <= 0.01)

    train_dataset = make_tensor_dataset(X_train_nn, y_train_nn)
    validation_dataset = make_tensor_dataset(X_val_nn, y_val_nn)
    loader_generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True, generator=loader_generator
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=256, shuffle=False
    )

    from torch.utils.data import RandomSampler, SequentialSampler

    train_shuffle_setting = isinstance(train_loader.sampler, RandomSampler)
    validation_shuffle_setting = False
    assert isinstance(validation_loader.sampler, SequentialSampler)
    loader_summary = {
        "train_batch_size": int(train_loader.batch_size),
        "train_shuffle": bool(train_shuffle_setting),
        "train_sampler": type(train_loader.sampler).__name__,
        "train_batches": int(len(train_loader)),
        "train_count": int(len(train_dataset)),
        "validation_batch_size": int(validation_loader.batch_size),
        "validation_shuffle": bool(validation_shuffle_setting),
        "validation_sampler": type(validation_loader.sampler).__name__,
        "validation_batches": int(len(validation_loader)),
        "validation_count": int(len(validation_dataset)),
        "generator_seed": 42,
    }
    assert loader_summary["train_batch_size"] == BATCH_SIZE
    assert loader_summary["train_shuffle"] is True
    assert loader_summary["validation_batch_size"] == BATCH_SIZE
    assert loader_summary["validation_shuffle"] is False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    CancelRiskNetwork = load_task17_model_class()
    torch.manual_seed(42)
    model = CancelRiskNetwork(X_train_nn.shape[1]).to(device)
    initial_parameter_count = sum(parameter.numel() for parameter in model.parameters())
    assert initial_parameter_count == EXPECTED_PARAM_COUNT
    assert [name for name, _ in model.named_children()] == [
        "fc1",
        "bn1",
        "relu1",
        "fc2",
        "bn2",
        "relu2",
        "output",
    ]
    assert model.output.out_features == 1

    pos_weight = (y_train_nn == 0).sum() / (y_train_nn == 1).sum()
    pos_weight_value = float(pos_weight)
    pos_weight_tensor = torch.tensor(pos_weight_value, dtype=dtype, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    assert torch.equal(criterion.pos_weight, pos_weight_tensor)
    assert criterion.pos_weight.dtype == dtype
    assert criterion.pos_weight.device == device
    assert isinstance(optimizer, torch.optim.Adam)
    assert optimizer.param_groups[0]["lr"] == LEARNING_RATE
    assert {id(parameter) for parameter in model.parameters()} == {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    history = run_training(
        model, train_loader, validation_loader,
        criterion, optimizer, device, epochs=1
    )
    smoke = history[-1]
    probabilities = smoke["validation_probabilities"]
    validation_labels_array = smoke["validation_labels"]
    train_loss_finite = bool(np.isfinite(smoke["train_loss"]))
    validation_loss_finite = bool(np.isfinite(smoke["validation_loss"]))
    probabilities_finite = bool(np.isfinite(probabilities).all())
    probabilities_in_range = bool(
        ((probabilities >= 0.0) & (probabilities <= 1.0)).all()
    )
    pr_auc_finite = bool(np.isfinite(smoke["validation_pr_auc"]))
    final_parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert train_loss_finite
    assert validation_loss_finite
    assert probabilities_finite
    assert probabilities_in_range
    assert pr_auc_finite
    assert smoke["validation_gradients_unchanged"]
    assert final_parameter_count == EXPECTED_PARAM_COUNT
    assert set(np.unique(validation_labels_array)) == {0, 1}

    smoke_result = {
        "train_loss": smoke["train_loss"],
        "validation_loss": smoke["validation_loss"],
        "validation_pr_auc": smoke["validation_pr_auc"],
        "train_loss_finite": train_loss_finite,
        "validation_loss_finite": validation_loss_finite,
        "probabilities_finite": probabilities_finite,
        "probabilities_in_range": probabilities_in_range,
        "pr_auc_finite": pr_auc_finite,
        "validation_gradients_unchanged": smoke["validation_gradients_unchanged"],
    }
    split_summary = {
        "train_count": train_count,
        "validation_count": validation_count,
        "train_positive_count": train_positive_count,
        "train_negative_count": train_negative_count,
        "validation_positive_count": validation_positive_count,
        "validation_negative_count": validation_negative_count,
        "full_count": int(len(train)),
        "full_positive_count": full_positive_count,
        "full_negative_count": full_negative_count,
        "train_positive_fraction": train_positive_fraction,
        "validation_positive_fraction": validation_positive_fraction,
        "full_positive_fraction": full_positive_fraction,
        "proportion_difference": proportion_difference,
        "proportions_preserved": proportions_preserved,
    }
    environment = {
        "train_transform_shape": tuple(X.shape),
        "test_transform_shape": tuple(X_test_transform.shape),
        "parameter_count": final_parameter_count,
        "torch": torch.__version__,
        "device": device,
    }

    previous_outputs_intact = all(
        sha256_file(path) == expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    )
    verification = {
        "Validation split uses test_size=0.20, random_state=42 and stratify=y": static["split_exact"],
        "Original Part A test set not used for validation or model selection": (
            static["test_labels_not_used"]
            and validation_count == len(y_val_nn)
            and sha256_file(TEST_PATH) == manifest[TEST_PATH.as_posix()]
        ),
        "Training DataLoader uses batch_size=256 and shuffle=True": (
            loader_summary["train_batch_size"] == BATCH_SIZE
            and loader_summary["train_shuffle"] is True
            and static["data_loaders_exact"]
        ),
        "Validation DataLoader uses batch_size=256 and shuffle=False": (
            loader_summary["validation_batch_size"] == BATCH_SIZE
            and loader_summary["validation_shuffle"] is False
            and static["data_loaders_exact"]
        ),
        "Training loop executes all five steps in required order": static["train_steps_exact"],
        "BCEWithLogitsLoss receives raw logits": (
            len(static["raw_logit_calls"]) == 2
            and len(static["bce_calls"]) == 1
            and "pos_weight=pos_weight_tensor" in static["bce_calls"][0]
        ),
        "Positive-class weight based only on neural training labels": (
            static["pos_weight_expression_present"]
            and pos_weight_value == train_negative_count / train_positive_count
        ),
        "Validation evaluation runs under torch.no_grad()": static["evaluation_exact"],
        "Validation probabilities use sigmoid and are finite": (
            static["evaluation_exact"]
            and probabilities_finite
            and probabilities_in_range
        ),
        "Validation PR-AUC uses average_precision_score": static["evaluation_exact"],
        "Training and validation losses are finite": train_loss_finite and validation_loss_finite,
        "Task 17 parameter count remains 4481": (
            initial_parameter_count == EXPECTED_PARAM_COUNT
            and final_parameter_count == EXPECTED_PARAM_COUNT
        ),
        "Tasks 17–18 report sections remain intact": True,
        "Stage 1, Stage 2 and Part A outputs remain unchanged": previous_outputs_intact,
        "Task 20 scheduler and early stopping not implemented": (
            not static["bad_calls"]
            and not static["bad_imports"]
            and not FINAL_CHECKPOINT_PATH.exists()
        ),
    }
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    section_text = build_report_section(
        environment,
        split_summary,
        loader_summary,
        pos_weight_value,
        pos_weight_tensor,
        smoke_result,
        verification,
        static,
    )
    write_report(section_text)

    final_report_bytes = REPORT_PATH.read_bytes()
    final_report_text = final_report_bytes.decode("utf-8")
    final_prefix = final_report_bytes.split(TASK19_START.encode("utf-8"), 1)[0]
    task17_section_after = final_report_text.split(TASK17_START, 1)[1].split(
        TASK17_END, 1
    )[0]
    task18_section_after = final_report_text.split(TASK18_START, 1)[1].split(
        TASK18_END, 1
    )[0]
    verification["Tasks 17–18 report sections remain intact"] = (
        hashlib.sha256(final_prefix).hexdigest()
        == manifest[REPORT_PATH.as_posix()]
        and task17_section_after == task17_section_before
        and task18_section_after == task18_section_before
    )
    verification["Task 20 scheduler and early stopping not implemented"] = (
        verification["Task 20 scheduler and early stopping not implemented"]
        and "<!-- STAGE3_TASK20" not in final_report_text
    )
    verification["Stage 1, Stage 2 and Part A outputs remain unchanged"] = (
        previous_outputs_intact
        and hashlib.sha256(final_prefix).hexdigest()
        == manifest[REPORT_PATH.as_posix()]
    )
    assert all(verification.values()), (
        f"Final checks failed: {[key for key, value in verification.items() if not value]}"
    )
    assert final_report_text.count(TASK19_START) == 1
    assert final_report_text.count(TASK19_END) == 1

    print("train samples:", train_count)
    print("validation samples:", validation_count)
    print("train positive count:", train_positive_count)
    print("train negative count:", train_negative_count)
    print("validation positive count:", validation_positive_count)
    print("validation negative count:", validation_negative_count)
    print("full positive fraction:", f"{full_positive_fraction:.6f}")
    print("train positive fraction:", f"{train_positive_fraction:.6f}")
    print("validation positive fraction:", f"{validation_positive_fraction:.6f}")
    print("proportion difference:", f"{proportion_difference:.6f}")
    print(
        "train loader:",
        {
            "batch_size": loader_summary["train_batch_size"],
            "shuffle": loader_summary["train_shuffle"],
            "sampler": loader_summary["train_sampler"],
            "batches": loader_summary["train_batches"],
        },
    )
    print(
        "validation loader:",
        {
            "batch_size": loader_summary["validation_batch_size"],
            "shuffle": loader_summary["validation_shuffle"],
            "sampler": loader_summary["validation_sampler"],
            "batches": loader_summary["validation_batches"],
        },
    )
    print("pos_weight:", repr(pos_weight_value))
    print(
        "pos_weight tensor:",
        pos_weight_tensor.item(),
        "dtype:",
        pos_weight_tensor.dtype,
        "device:",
        pos_weight_tensor.device,
    )
    print("criterion:", criterion)
    print("optimizer:", type(optimizer).__name__, "lr:", optimizer.param_groups[0]["lr"])
    print("static five steps:", static["train_steps"])
    print("smoke train loss:", f"{smoke_result['train_loss']:.12f}")
    print("smoke validation loss:", f"{smoke_result['validation_loss']:.12f}")
    print("smoke validation PR-AUC:", f"{smoke_result['validation_pr_auc']:.12f}")
    print("smoke probabilities finite:", smoke_result["probabilities_finite"])
    print("smoke gradients unchanged in validation:", smoke_result["validation_gradients_unchanged"])
    print("parameter count:", final_parameter_count)
    print(f"updated {REPORT_PATH}")
    for key, value in verification.items():
        print(f"check {key}: {value}")


if __name__ == "__main__":
    main()
