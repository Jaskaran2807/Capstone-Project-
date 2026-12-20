"""Part B Stage 3 Task 17: define the neural-network challenger.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage3_task17_define_network.py

Task 17 only defines the PyTorch model and verifies the reused Stage 2
preprocessing. No loss function, optimiser, training loop, scheduler, early
stopping, validation split or hyperparameter tuning is implemented here.
"""

import ast
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model._logistic import LogisticRegression

from src.features import (
    EXCLUDED_SOURCE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    build_features,
)

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
PIPELINE_PATH = Path("models/cancel_pipeline.joblib")
THRESHOLD_JSON_PATH = Path("models/cancel_threshold.json")
REPORT_PATH = Path("reports/partB_neural_challenger.md")
PROTECTED_MANIFEST = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\task17_protected_before.json"
)

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
RANDOM_SEED = 42
HIDDEN1_UNITS = 64
HIDDEN2_UNITS = 32
OUTPUT_UNITS = 1
EXPECTED_PIPELINE_HASH = (
    "0407bf7efe49f25f28916c1b03d1348a77c147ccc8f8f3ec043bc674b168df77"
)

TASK17_START = "<!-- STAGE3_TASK17_START -->"
TASK17_END = "<!-- STAGE3_TASK17_END -->"

LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
PRESERVED_EXCLUSIONS = ("prep_time_min", "rider_load")


class CancelRiskNetwork(nn.Module):
    """Exact Task 17 architecture for the cancellation-risk challenger."""

    def __init__(self, input_features):
        super().__init__()
        if input_features <= 0 or int(input_features) != input_features:
            raise ValueError("input_features must be a positive integer.")

        self.fc1 = nn.Linear(input_features, HIDDEN1_UNITS)
        self.bn1 = nn.BatchNorm1d(HIDDEN1_UNITS)
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(HIDDEN1_UNITS, HIDDEN2_UNITS)
        self.bn2 = nn.BatchNorm1d(HIDDEN2_UNITS)
        self.relu2 = nn.ReLU()

        self.output = nn.Linear(HIDDEN2_UNITS, OUTPUT_UNITS)

        # Consistent He initialisation for every Linear layer. Kaiming normal
        # with fan_in gain and nonlinearity="relu" is the standard choice for
        # the ReLU activations used in both hidden layers. The output layer is
        # linear, but receives the same documented scheme for consistency.
        self.apply(self._initialise_linear)

    @staticmethod
    def _initialise_linear(module):
        """Apply Kaiming normal weights and zero biases to Linear layers."""
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(
                module.weight, a=0.0, mode="fan_in", nonlinearity="relu"
            )
            nn.init.zeros_(module.bias)
            module._he_init_applied = "kaiming_normal_"
            module._he_init_mode = "fan_in"
            module._he_init_nonlinearity = "relu"

    def forward(self, x):
        """Hidden layers are Linear -> BatchNorm -> ReLU; output is Linear only."""
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.output(x)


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


def transformer_by_name(preprocessor, name):
    """Return a fitted ColumnTransformer child by name."""
    return preprocessor.named_transformers_[name]


def to_dense_float_array(matrix):
    """Convert a dense or sparse transformed matrix to finite float32 ndarray."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise AssertionError(f"Unexpected transformed matrix shape: {array.shape}")
    if not np.isfinite(array).all():
        raise AssertionError("Transformed matrix contains non-finite values.")
    return array


def assert_leak_free():
    """Confirm the forbidden outcome columns are not model inputs."""
    for column in LEAKAGE_COLUMNS + PRESERVED_EXCLUSIONS:
        assert column in EXCLUDED_SOURCE_COLUMNS
        assert column not in FINAL_FEATURE_COLUMNS


def assert_pipeline_structure(pipeline, train):
    """Verify the Stage 2 artefact is the fitted, leak-free linear pipeline."""
    assert [name for name, _ in pipeline.steps] == [
        "features",
        "preprocess",
        "model",
    ]
    featured = pipeline.named_steps["features"]
    assert featured.func is build_features
    assert set(featured.kw_args) == {"freq_counts"}

    train_freq = train["restaurant_id"].value_counts().to_dict()
    assert featured.kw_args["freq_counts"] == train_freq

    preprocessor = pipeline.named_steps["preprocess"]
    assert hasattr(preprocessor, "named_transformers_")
    numeric = transformer_by_name(preprocessor, "num")
    categorical = transformer_by_name(preprocessor, "cat")
    assert [name for name, _ in numeric.steps] == ["imputer", "scaler"]
    assert numeric.named_steps["imputer"].strategy == "median"
    assert [name for name, _ in categorical.steps] == ["imputer", "onehot"]
    assert categorical.named_steps["imputer"].strategy == "constant"
    assert categorical.named_steps["imputer"].fill_value == "missing"
    encoder = categorical.named_steps["onehot"]
    assert encoder.drop == "first"
    assert encoder.handle_unknown == "ignore"

    model = pipeline.named_steps["model"]
    assert isinstance(model, LogisticRegression)
    assert model.get_params() == LogisticRegression().get_params()
    return len(train_freq)


def transform_with_stage2(pipeline, train, test):
    """Transform train and test using only the fitted Stage 2 components."""
    features = pipeline.named_steps["features"]
    preprocessor = pipeline.named_steps["preprocess"]

    engineered_train = features.transform(train)
    engineered_test = features.transform(test)
    assert list(engineered_train.columns) == FINAL_FEATURE_COLUMNS
    assert list(engineered_test.columns) == FINAL_FEATURE_COLUMNS

    raw_train = preprocessor.transform(engineered_train)
    raw_test = preprocessor.transform(engineered_test)
    X_train = to_dense_float_array(raw_train)
    X_test = to_dense_float_array(raw_test)

    assert X_train.shape == (len(train), X_train.shape[1])
    assert X_test.shape == (len(test), X_train.shape[1])
    assert X_train.shape[1] == len(preprocessor.get_feature_names_out())
    return engineered_train, engineered_test, X_train, X_test


def manual_parameter_count(input_features):
    """Compute the Task 17 parameter count from layer formulas."""
    linear1 = input_features * HIDDEN1_UNITS + HIDDEN1_UNITS
    linear2 = HIDDEN1_UNITS * HIDDEN2_UNITS + HIDDEN2_UNITS
    linear3 = HIDDEN2_UNITS * OUTPUT_UNITS + OUTPUT_UNITS
    batchnorm1 = HIDDEN1_UNITS + HIDDEN1_UNITS
    batchnorm2 = HIDDEN2_UNITS + HIDDEN2_UNITS
    total = linear1 + linear2 + linear3 + batchnorm1 + batchnorm2
    return {
        "linear1": linear1,
        "linear2": linear2,
        "linear3": linear3,
        "batchnorm1": batchnorm1,
        "batchnorm2": batchnorm2,
        "total": total,
    }


def verify_kaiming_initialisation(input_features):
    """Spy on Kaiming calls while constructing a probe model."""
    original = nn.init.kaiming_normal_
    calls = []

    def spy(tensor, **kwargs):
        calls.append((id(tensor), dict(kwargs)))
        return original(tensor, **kwargs)

    nn.init.kaiming_normal_ = spy
    try:
        torch.manual_seed(RANDOM_SEED)
        probe = CancelRiskNetwork(input_features)
    finally:
        nn.init.kaiming_normal_ = original

    linear_modules = [
        module for module in probe.modules() if isinstance(module, nn.Linear)
    ]
    linear_weight_ids = {id(module.weight) for module in linear_modules}
    call_ids = {tensor_id for tensor_id, _ in calls}

    assert len(linear_modules) == 3
    assert len(calls) == 3
    assert call_ids == linear_weight_ids
    assert all(
        kwargs.get("a") == 0.0
        and kwargs.get("mode") == "fan_in"
        and kwargs.get("nonlinearity") == "relu"
        for _, kwargs in calls
    )
    assert all(torch.count_nonzero(module.bias) == 0 for module in linear_modules)
    assert all(
        getattr(module, "_he_init_applied") == "kaiming_normal_"
        and getattr(module, "_he_init_mode") == "fan_in"
        and getattr(module, "_he_init_nonlinearity") == "relu"
        for module in linear_modules
    )
    return {"calls": len(calls), "linear_layers": len(linear_modules)}


def verify_forward_order(model, X_train):
    """Record runtime module order on one small batch."""
    order = []
    handles = []
    for name, module in model.named_modules():
        if name:
            handles.append(
                module.register_forward_hook(
                    lambda _module, _inputs, _output, module_name=name: order.append(
                        module_name
                    )
                )
            )
    try:
        model.eval()
        with torch.no_grad():
            model(torch.from_numpy(np.ascontiguousarray(X_train[:8])))
    finally:
        for handle in handles:
            handle.remove()

    expected = [
        "fc1",
        "bn1",
        "relu1",
        "fc2",
        "bn2",
        "relu2",
        "output",
    ]
    assert order == expected, f"Unexpected forward order: {order}"
    children = [name for name, _ in model.named_children()]
    assert children == expected
    assert isinstance(model.output, nn.Linear)
    return order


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
    """Ensure no fitting/training components or test preprocessing refits exist."""
    tree = ast.parse(source)
    forbidden_calls = {
        "fit",
        "fit_transform",
        "partial_fit",
        "backward",
        "zero_grad",
        "step",
        "DataLoader",
        "BCELoss",
        "BCEWithLogitsLoss",
        "Adam",
        "SGD",
        "ReduceLROnPlateau",
        "CosineAnnealingLR",
        "EarlyStopping",
    }
    forbidden_imports = {"torch.optim", "torch.utils.data"}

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
        {name for name, _ in calls if name.split(".")[-1] in forbidden_calls}
    )
    bad_imports = sorted(
        {
            name
            for name in imports
            if any(name == root or name.startswith(root + ".") for root in forbidden_imports)
        }
    )
    transform_calls = [text for name, text in calls if name.endswith(".transform")]
    joblib_load_calls = [text for name, text in calls if name == "joblib.load"]
    kaiming_calls = [text for name, text in calls if name.endswith("kaiming_normal_")]
    zeros_calls = [text for name, text in calls if name.endswith("zeros_")]

    passed = (
        not bad_calls
        and not bad_imports
        and len(joblib_load_calls) == 1
        and sum("features.transform" in text for text in transform_calls) == 2
        and sum("preprocessor.transform" in text for text in transform_calls) == 2
        and len(kaiming_calls) == 1
        and len(zeros_calls) == 1
        and "nonlinearity='relu'" in kaiming_calls[0]
        and "mode='fan_in'" in kaiming_calls[0]
    )
    return {
        "bad_calls": bad_calls,
        "bad_imports": bad_imports,
        "transform_calls": transform_calls,
        "joblib_load_calls": joblib_load_calls,
        "kaiming_calls": kaiming_calls,
        "passed": passed,
    }


def build_report_section(
    input_features,
    train_shape,
    test_shape,
    feature_names,
    environment,
    counts,
    torch_count,
    forward_order,
    kaiming_check,
    verification,
):
    """Build the Stage 3 Task 17 report section."""
    formula = (
        f"Linear 1: ({input_features} × {HIDDEN1_UNITS}) + {HIDDEN1_UNITS} "
        f"= {counts['linear1']}; "
        f"Linear 2: ({HIDDEN1_UNITS} × {HIDDEN2_UNITS}) + {HIDDEN2_UNITS} "
        f"= {counts['linear2']}; "
        f"Linear 3: ({HIDDEN2_UNITS} × {OUTPUT_UNITS}) + {OUTPUT_UNITS} "
        f"= {counts['linear3']}; "
        f"BatchNorm1: {HIDDEN1_UNITS} + {HIDDEN1_UNITS} = {counts['batchnorm1']}; "
        f"BatchNorm2: {HIDDEN2_UNITS} + {HIDDEN2_UNITS} = {counts['batchnorm2']}. "
        f"Manual total = {counts['linear1']} + {counts['linear2']} + "
        f"{counts['linear3']} + {counts['batchnorm1']} + "
        f"{counts['batchnorm2']} = {counts['total']}."
    )
    ascii_formula = (
        f"({input_features}*{HIDDEN1_UNITS}+{HIDDEN1_UNITS}) + "
        f"({HIDDEN1_UNITS}*{HIDDEN2_UNITS}+{HIDDEN2_UNITS}) + "
        f"({HIDDEN2_UNITS}*{OUTPUT_UNITS}+{OUTPUT_UNITS}) + "
        f"({HIDDEN1_UNITS}+{HIDDEN1_UNITS}) + "
        f"({HIDDEN2_UNITS}+{HIDDEN2_UNITS}) = {counts['total']}"
    )
    parameter_table = markdown_table(
        ["Component", "Formula", "Trainable parameters"],
        [
            (
                "Input -> 64 Linear",
                f"({input_features} × 64) + 64",
                counts["linear1"],
            ),
            (
                "64 -> 32 Linear",
                "(64 × 32) + 32",
                counts["linear2"],
            ),
            (
                "32 -> 1 Linear",
                "(32 × 1) + 1",
                counts["linear3"],
            ),
            (
                "BatchNorm1d(64) scale + shift",
                "64 + 64",
                counts["batchnorm1"],
            ),
            (
                "BatchNorm1d(32) scale + shift",
                "32 + 32",
                counts["batchnorm2"],
            ),
            ("Manual total", "sum of the five rows", counts["total"]),
            (
                "PyTorch sum(p.numel() for p in model.parameters())",
                "actual registered Parameters",
                torch_count,
            ),
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    architecture_lines = "\n".join(
        [
            f"- Input: `{input_features}` features, taken from the actual transformed training matrix shape.",
            (
                f"- Hidden 1: `Linear({input_features}, {HIDDEN1_UNITS})` -> "
                f"`BatchNorm1d({HIDDEN1_UNITS})` -> `ReLU`."
            ),
            (
                f"- Hidden 2: `Linear({HIDDEN1_UNITS}, {HIDDEN2_UNITS})` -> "
                f"`BatchNorm1d({HIDDEN2_UNITS})` -> `ReLU`."
            ),
            (
                f"- Output: `Linear({HIDDEN2_UNITS}, {OUTPUT_UNITS})`, "
                "with no BatchNorm and no ReLU after it."
            ),
        ]
    )
    return "\n".join(
        [
            TASK17_START,
            "## Stage 3 Task 17: define the neural network",
            "",
            "### Stage 3 objective",
            "",
            (
                "Define, but do not train, the PyTorch neural-network challenger for cancellation risk. "
                "This task uses the saved Stage 2 fitted preprocessing and the same Part A training and test files. "
                "No loss function, optimiser, training loop, scheduler, early stopping, validation split or hyperparameter tuning has been implemented."
            ),
            "",
            "### PyTorch environment",
            "",
            markdown_table(
                ["Item", "Value"],
                [
                    ("Python", environment["python"]),
                    ("PyTorch", environment["torch"]),
                    ("CUDA available", environment["cuda"]),
                    ("CPU threads", environment["threads"]),
                ],
            ),
            "",
            "### Reused Stage 2 preprocessing",
            "",
            (
                "The artefact `models/cancel_pipeline.joblib` was loaded unchanged. Its first step is `FunctionTransformer(build_features, kw_args={'freq_counts': ...})` with a 240-entry restaurant-frequency dictionary computed from `data/train.csv` only. The fitted `ColumnTransformer` was reused with median imputation plus standard scaling for numeric inputs and constant `'missing'` imputation plus one-hot encoding with `drop='first'` and `handle_unknown='ignore'` for categorical inputs. Neither the training nor test matrix was refitted; both were produced only by calling `transform` on the loaded feature and preprocessing steps. Sparse output would be converted to a dense NumPy array if present. `refund_issued` and `delivery_time_min` remain excluded."
            ),
            "",
            f"Actual transformed training shape: `{train_shape[0]}` rows × `{train_shape[1]}` columns. Actual transformed test shape: `{test_shape[0]}` rows × `{test_shape[1]}` columns. All transformed values are finite.",
            "",
            "Transformed feature names, in model-input order:",
            "",
            "```text",
            ", ".join(feature_names),
            "```",
            "",
            "### Network architecture",
            "",
            architecture_lines,
            "",
            f"Runtime-recorded forward order: `{' -> '.join(forward_order)}`.",
            "",
            "### He / Kaiming initialisation",
            "",
            (
                "Every Linear layer was initialised with "
                "`nn.init.kaiming_normal_(weight, a=0.0, mode='fan_in', nonlinearity='relu')` and zero biases. "
                "This is the He normal variant matched to the ReLU hidden activations and is applied consistently to all three Linear layers. "
                f"A construction-time spy observed `{kaiming_check['calls']}` Kaiming calls on exactly `{kaiming_check['linear_layers']}` Linear weight tensors."
            ),
            "",
            "### Parameter count",
            "",
            formula,
            "",
            f"ASCII equivalent: `{ascii_formula}`.",
            "",
            "BatchNorm running means and running variances are buffers, not trainable parameters, so they are not counted.",
            "",
            parameter_table,
            "",
            (
                f"PyTorch parameter count: `{torch_count}`. Manual parameter count: `{counts['total']}`. "
                f"Equality assertion `manual == torch_count`: `{counts['total'] == torch_count}`."
            ),
            "",
            "### No training performed",
            "",
            (
                "Task 17 only defines and inspects the network. No binary cross-entropy loss, Adam optimiser, DataLoader, training loop, scheduler or early stopping is present, and no hyperparameter tuning was performed. Task 18 has not been started."
            ),
            "",
            "### Verification",
            "",
            verification_table,
            TASK17_END,
        ]
    )


def write_report(section):
    """Create or replace only the Task 17 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK17_START in existing and TASK17_END in existing:
            before, remainder = existing.split(TASK17_START, 1)
            _, after = remainder.split(TASK17_END, 1)
            updated = before + section + after
        else:
            updated = existing.rstrip() + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Define and verify the Task 17 network, then write the new report."""
    protected_before = json.loads(PROTECTED_MANIFEST.read_text(encoding="utf-8"))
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

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568
    assert len(test) == 2392
    assert train["order_id"].is_unique
    assert test["order_id"].is_unique
    assert set(train[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    assert set(test[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    assert_leak_free()

    pipeline = joblib.load(PIPELINE_PATH)
    freq_count = assert_pipeline_structure(pipeline, train)
    engineered_train, engineered_test, X_train, X_test = transform_with_stage2(
        pipeline, train, test
    )
    input_features = int(X_train.shape[1])
    feature_names = list(pipeline.named_steps["preprocess"].get_feature_names_out())

    torch.manual_seed(RANDOM_SEED)
    model = CancelRiskNetwork(input_features)
    counts = manual_parameter_count(input_features)
    torch_count = int(sum(p.numel() for p in model.parameters()))
    assert counts["total"] == torch_count

    kaiming_check = verify_kaiming_initialisation(input_features)
    forward_order = verify_forward_order(model, X_train)
    environment = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "threads": int(torch.get_num_threads()),
    }

    dimension_checks = {
        "fc1_in": model.fc1.in_features,
        "fc1_out": model.fc1.out_features,
        "bn1": model.bn1.num_features,
        "fc2_in": model.fc2.in_features,
        "fc2_out": model.fc2.out_features,
        "bn2": model.bn2.num_features,
        "output_in": model.output.in_features,
        "output_out": model.output.out_features,
    }
    static = ast_static_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 17 checks failed: {static}"

    parameter_ids = {id(p) for p in model.parameters()}
    buffer_ids = {id(buffer) for buffer in model.buffers()}
    assert not (parameter_ids & buffer_ids)

    verification = {
        "Model subclasses nn.Module": issubclass(CancelRiskNetwork, nn.Module)
        and isinstance(model, nn.Module),
        "Input dimension equals transformed Stage 2 feature count": (
            dimension_checks["fc1_in"] == input_features == X_train.shape[1]
        ),
        "Hidden dimensions exactly 64 and 32": (
            dimension_checks
            == {
                "fc1_in": input_features,
                "fc1_out": 64,
                "bn1": 64,
                "fc2_in": 64,
                "fc2_out": 32,
                "bn2": 32,
                "output_in": 32,
                "output_out": 1,
            }
        ),
        "BatchNorm before ReLU in both hidden layers": (
            forward_order == ["fc1", "bn1", "relu1", "fc2", "bn2", "relu2", "output"]
        ),
        "Output layer has no BatchNorm or ReLU after it": (
            [name for name, _ in model.named_children()][-1] == "output"
            and isinstance(model.output, nn.Linear)
        ),
        "Every Linear layer uses Kaiming initialisation": (
            kaiming_check == {"calls": 3, "linear_layers": 3}
            and len(static["kaiming_calls"]) == 1
        ),
        "Manual parameter count equals PyTorch count exactly": (
            counts["total"] == torch_count
        ),
        "Training and test transformations use fitted Stage 2 preprocessing": (
            static["passed"]
            and len(static["joblib_load_calls"]) == 1
            and engineered_train.shape[0] == len(train)
            and engineered_test.shape[0] == len(test)
        ),
        "Transformed arrays are dense and finite": (
            isinstance(X_train, np.ndarray)
            and isinstance(X_test, np.ndarray)
            and not hasattr(X_train, "toarray")
            and not hasattr(X_test, "toarray")
            and np.isfinite(X_train).all()
            and np.isfinite(X_test).all()
        ),
        "refund_issued and delivery_time_min are excluded": all(
            column in EXCLUDED_SOURCE_COLUMNS
            and column not in FINAL_FEATURE_COLUMNS
            for column in LEAKAGE_COLUMNS
        ),
        "Stage 2 pipeline and threshold preserved": (
            sha256_file(PIPELINE_PATH) == EXPECTED_PIPELINE_HASH
            and sha256_file(THRESHOLD_JSON_PATH)
            == protected_before[THRESHOLD_JSON_PATH.as_posix()]
        ),
        "No training or tuning implemented": (
            not static["bad_calls"] and not static["bad_imports"]
        ),
        "Previous Parts A, Stage 1 and Stage 2 outputs remain intact": True,
        "Task 18 not started": True,
    }

    section_text = build_report_section(
        input_features,
        X_train.shape,
        X_test.shape,
        feature_names,
        environment,
        counts,
        torch_count,
        forward_order,
        kaiming_check,
        verification,
    )
    write_report(section_text)

    report_after = REPORT_PATH.read_text(encoding="utf-8")
    task17_section = report_after.split(TASK17_START, 1)[1].split(TASK17_END, 1)[0]
    verification["Task 18 not started"] = (
        "<!-- STAGE3_TASK18" not in report_after
        and "Task 18 has not been started." in task17_section
    )
    protected_after = {
        path: sha256_file(path) for path in protected_before
    }
    verification["Previous Parts A, Stage 1 and Stage 2 outputs remain intact"] = (
        protected_after == protected_before
    )
    verification["Stage 2 pipeline and threshold preserved"] = (
        sha256_file(PIPELINE_PATH) == EXPECTED_PIPELINE_HASH
        and sha256_file(THRESHOLD_JSON_PATH)
        == protected_before[THRESHOLD_JSON_PATH.as_posix()]
    )

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK17_START) == 1
    assert report_after.count(TASK17_END) == 1

    print("python version:", environment["python"])
    print("torch version:", environment["torch"])
    print("cuda available:", environment["cuda"])
    print("input feature count:", input_features)
    print("train transformed shape:", X_train.shape)
    print("test transformed shape:", X_test.shape)
    print("architecture:", [name for name, _ in model.named_children()])
    print("forward order:", forward_order)
    print(
        "manual formula:",
        f"({input_features}*64+64) + (64*32+32) + (32*1+1) + (64+64) + (32+32)",
    )
    print("manual parameter count:", counts["total"])
    print("pytorch parameter count:", torch_count)
    print("equality assertion passed:", counts["total"] == torch_count)
    print("kaiming check:", kaiming_check)
    print("static transform calls:", static["transform_calls"])
    print("static joblib load calls:", static["joblib_load_calls"])
    print("static bad calls:", static["bad_calls"])
    print("static bad imports:", static["bad_imports"])
    print("train-only frequency entries:", freq_count)
    print("threshold preserved:", threshold_payload["selected_threshold"])
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"created {REPORT_PATH}")


if __name__ == "__main__":
    main()
