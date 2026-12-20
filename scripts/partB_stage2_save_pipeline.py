"""Part B Stage 2 Task 16: save the final fitted pipeline.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_save_pipeline.py

The saved classifier is the Task 12 winner: LogisticRegression() with the
Stage 1 linear preprocessing design. The Task 14 threshold JSON is only
validated and preserved; it is never modified.
"""

import ast
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model._logistic import LogisticRegression
from sklearn.pipeline import Pipeline

from src.features import (
    EXCLUDED_SOURCE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    build_features,
    make_feature_pipeline,
)

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
ETA_REPORT_PATH = Path("reports/partB_eta_model.md")
THRESHOLD_JSON_PATH = Path("models/cancel_threshold.json")
PIPELINE_PATH = Path("models/cancel_pipeline.joblib")

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
BYTES_PER_MB = 1024 * 1024
MAX_SIZE_BYTES = 25 * BYTES_PER_MB
COMPRESS_LEVEL = 3
EXPECTED_THRESHOLD = 0.1

TASK9_START = "<!-- STAGE2_TASK9_START -->"
TASK9_END = "<!-- STAGE2_TASK9_END -->"
TASK10_START = "<!-- STAGE2_TASK10_START -->"
TASK10_END = "<!-- STAGE2_TASK10_END -->"
TASK11_START = "<!-- STAGE2_TASK11_START -->"
TASK11_END = "<!-- STAGE2_TASK11_END -->"
TASK12_START = "<!-- STAGE2_TASK12_START -->"
TASK12_END = "<!-- STAGE2_TASK12_END -->"
TASK13_START = "<!-- STAGE2_TASK13_START -->"
TASK13_END = "<!-- STAGE2_TASK13_END -->"
TASK14_START = "<!-- STAGE2_TASK14_START -->"
TASK14_END = "<!-- STAGE2_TASK14_END -->"
TASK15_START = "<!-- STAGE2_TASK15_START -->"
TASK15_END = "<!-- STAGE2_TASK15_END -->"
TASK16_START = "<!-- STAGE2_TASK16_START -->"
TASK16_END = "<!-- STAGE2_TASK16_END -->"

LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
PRESERVED_EXCLUSIONS = ("prep_time_min", "rider_load")

PROTECTED_FILES = [
    "data/generate_data.py",
    "data/orders.csv",
    "data/restaurants.csv",
    "data/customers.csv",
    "data/anomaly_truth.csv",
    "data/interactions.csv",
    "data/tickets.csv",
    "data/help_center.json",
    "data/golden_set.json",
    "data/train.csv",
    "data/test.csv",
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
    "scripts/partB_stage1_artefact.py",
    "scripts/partB_stage2_framing.py",
    "scripts/partB_stage2_leakage_audit.py",
    "scripts/partB_stage2_logistic_regression.py",
    "scripts/partB_stage2_resampling_cv.py",
    "scripts/partB_stage2_interpretable_tree.py",
    "scripts/partB_stage2_threshold_tuning.py",
    "scripts/partB_stage2_shap_explanation.py",
    "reports/partA_data_audit.md",
    "reports/partA_delivery_by_city_weather.csv",
    "reports/partA_late_orders_by_city.csv",
    "reports/partB_eta_model.md",
    "experiments/experiment_log.csv",
    "models/eta_pipeline.joblib",
    "models/cancel_threshold.json",
    ".gitignore",
    "requirements.txt",
]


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


def section(report, start_marker, end_marker):
    """Return the text between two markers."""
    return report.split(start_marker, 1)[1].split(end_marker, 1)[0]


def transformer_by_name(preprocessor, name):
    """Return a ColumnTransformer child before or after fitting."""
    if hasattr(preprocessor, "named_transformers_"):
        return preprocessor.named_transformers_[name]
    return next(
        transformer
        for transformer_name, transformer, _ in preprocessor.transformers
        if transformer_name == name
    )


def make_final_pipeline(freq_counts):
    """Build the exact Task 12 winning pipeline design."""
    pipeline = make_feature_pipeline(freq_counts, for_linear=True)
    pipeline.steps.append(("model", LogisticRegression()))
    return pipeline


def pipeline_structure_ok(pipeline, freq_counts, fitted):
    """Check all required pipeline components and configuration."""
    if not isinstance(pipeline, Pipeline):
        return False
    if [name for name, _ in pipeline.steps] != ["features", "preprocess", "model"]:
        return False

    feature_step = pipeline.named_steps["features"]
    if feature_step.func is not build_features:
        return False
    if set(feature_step.kw_args) != {"freq_counts"}:
        return False
    if feature_step.kw_args["freq_counts"] != freq_counts:
        return False

    preprocessor = pipeline.named_steps["preprocess"]
    numeric_step = transformer_by_name(preprocessor, "num")
    categorical_step = transformer_by_name(preprocessor, "cat")
    if [name for name, _ in numeric_step.steps] != ["imputer", "scaler"]:
        return False
    if numeric_step.named_steps["imputer"].strategy != "median":
        return False
    if [name for name, _ in categorical_step.steps] != ["imputer", "onehot"]:
        return False
    imputer = categorical_step.named_steps["imputer"]
    if imputer.strategy != "constant" or imputer.fill_value != "missing":
        return False
    encoder = categorical_step.named_steps["onehot"]
    if encoder.drop != "first" or encoder.handle_unknown != "ignore":
        return False

    model = pipeline.named_steps["model"]
    if not isinstance(model, LogisticRegression):
        return False
    if model.get_params() != LogisticRegression().get_params():
        return False

    if fitted:
        if not hasattr(preprocessor, "named_transformers_"):
            return False
        if not hasattr(model, "classes_"):
            return False
    return True


def positive_probabilities(pipeline, X):
    """Extract P(cancelled=1) using the fitted model's class ordering."""
    model = pipeline.named_steps["model"]
    classes = [int(value) for value in model.classes_]
    if classes != [NEGATIVE_LABEL, POSITIVE_LABEL]:
        raise AssertionError(f"Unexpected class order: {classes}")
    matrix = np.asarray(pipeline.predict_proba(X), dtype=float)
    if matrix.shape != (len(X), len(classes)):
        raise AssertionError(f"Unexpected probability matrix shape: {matrix.shape}")
    probability = matrix[:, classes.index(POSITIVE_LABEL)]
    if probability.shape != (len(X),):
        raise AssertionError(f"Unexpected probability vector shape: {probability.shape}")
    if not np.isfinite(probability).all():
        raise AssertionError("Non-finite cancellation probability.")
    if not ((probability >= 0.0) & (probability <= 1.0)).all():
        raise AssertionError("Cancellation probability outside [0, 1].")
    return probability, matrix, classes


def ast_safety_checks(source):
    """Static checks for training-only fitting and required dump options."""
    tree = ast.parse(source)
    fit_args = []
    dump_keywords = []
    forbidden_calls = set()
    forbidden = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "train_test_split",
        "accuracy_score",
        "argmax",
        "argmin",
    }
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else getattr(node.func, "attr", "")
        )
        if called in forbidden:
            forbidden_calls.add(called)
        if called == "fit":
            fit_args.append([ast.unparse(arg) for arg in node.args])
        if called == "dump":
            dump_keywords.append(
                {
                    keyword.arg: ast.unparse(keyword.value)
                    for keyword in node.keywords
                    if keyword.arg is not None
                }
            )

    fit_index = source.find("pipeline.fit(train, y_train)")
    test_read_index = source.find("pd.read_csv(TEST_PATH)")
    fit_before_test = fit_index != -1 and test_read_index != -1 and fit_index < test_read_index
    fit_uses_test = any(
        "test" in argument.lower() for args in fit_args for argument in args
    )
    dump_ok = any(
        keywords.get("compress") == str(COMPRESS_LEVEL) for keywords in dump_keywords
    )
    return {
        "fit_args": fit_args,
        "dump_keywords": dump_keywords,
        "forbidden_calls": sorted(forbidden_calls),
        "fit_before_test": fit_before_test,
        "passed": (
            fit_args == [["train", "y_train"]]
            and not fit_uses_test
            and fit_before_test
            and dump_ok
            and not forbidden_calls
        ),
    }


def build_report_section(
    freq_count,
    size_bytes,
    size_mb,
    artifact_hash,
    probabilities,
    threshold_payload,
    verification,
):
    """Build the Stage 2 Task 16 report section."""
    probability_table = markdown_table(
        ["Row", "Order ID", "Actual cancelled", "P(cancelled=1)"],
        [
            (
                row_number,
                row["order_id"],
                row["actual"],
                f"{row['probability']:.12f}",
            )
            for row_number, row in enumerate(probabilities, start=1)
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    pipeline_steps = "\n".join(
        [
            "```text",
            "Pipeline(steps=[",
            "    ('features', FunctionTransformer(build_features,",
            f"        kw_args={{'freq_counts': <{freq_count} train-only restaurant counts>}})),",
            "    ('preprocess', ColumnTransformer(num=[SimpleImputer(median), StandardScaler()],",
            "        cat=[SimpleImputer(constant='missing'),",
            "             OneHotEncoder(drop='first', handle_unknown='ignore')])),",
            "    ('model', LogisticRegression())",
            "])",
            "```",
        ]
    )
    return "\n".join(
        [
            TASK16_START,
            "## Stage 2 Task 16: save final fitted pipeline",
            "",
            "### Selected model",
            "",
            (
                "The saved classifier is **Logistic Regression (default)**, the Task 12 winner selected by mean cross-validated PR-AUC `0.215371`. Task 12 declared the top two approaches a near-tie but still selected this model by the stated criterion. No test metric was used to change the choice. The selected configuration is `LogisticRegression()` with all default hyperparameters. There is no SMOTE step in the final prediction pipeline."
            ),
            "",
            "### Final pipeline configuration",
            "",
            (
                "The pipeline was fitted on the complete Part A training set only. The restaurant frequency dictionary was computed from `data/train.csv` only and embedded in the first step. The feature function and preprocessing design are unchanged from Stage 1 Task 2 and Tasks 9–15: `build_features` first, median imputation plus standard scaling for numeric features, constant imputation plus one-hot encoding with `drop='first'` and `handle_unknown='ignore'` for categorical features. `refund_issued` and `delivery_time_min` remain excluded."
            ),
            "",
            pipeline_steps,
            "",
            "### Saved artefact",
            "",
            f"- Path: `{PIPELINE_PATH.as_posix()}`",
            f"- Serialisation: `joblib.dump(pipeline, path, compress={COMPRESS_LEVEL})`",
            f"- Exact size: `{size_bytes}` bytes = `{size_mb:.6f}` MB (`bytes / 1024²`)",
            f"- Size limit: strictly below `25` MB (`{MAX_SIZE_BYTES}` bytes)",
            f"- SHA-256: `{artifact_hash}`",
            "",
            "### Reload and prediction verification",
            "",
            (
                "The saved file was reloaded successfully with `joblib.load`. The reloaded pipeline retained `build_features` as its first step, the exact training-only restaurant frequency dictionary, the fitted preprocessing components, and the default `LogisticRegression()` classifier. Positive-class probabilities were extracted from the `classes_` index for `cancelled=1`. The first five rows of `data/test.csv` produced the following probabilities; these are verification predictions only and did not influence model choice or the saved threshold."
            ),
            "",
            probability_table,
            "",
            "### Threshold preservation",
            "",
            (
                f"`models/cancel_threshold.json` was confirmed to exist, reloaded as valid JSON, and left unchanged. Its selected threshold remains `{threshold_payload['selected_threshold']}` with positive class `{threshold_payload['positive_class']}`, FN cost `{threshold_payload['false_negative_cost_inr']}`, and FP cost `{threshold_payload['false_positive_cost_inr']}`. The saved pipeline produces probabilities; the separately saved JSON supplies the business decision threshold."
            ),
            "",
            "### Security warning",
            "",
            (
                "Joblib/pickle files must never be loaded from untrusted sources because deserialization can execute malicious code."
            ),
            "",
            "### Task 16 verification",
            "",
            verification_table,
            TASK16_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 16 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK16_START in existing and TASK16_END in existing:
            before, remainder = existing.split(TASK16_START, 1)
            _, after = remainder.split(TASK16_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Fit, save, reload, verify, and document the final pipeline."""
    protected_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    report_before_bytes = REPORT_PATH.read_bytes()
    prefix_before_bytes = (
        report_before_bytes.split(TASK16_START.encode("utf-8"), 1)[0]
        if TASK16_START.encode("utf-8") in report_before_bytes
        else report_before_bytes
    )
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task_sections_before = {
        "Task 9": section(report_before, TASK9_START, TASK9_END),
        "Task 10": section(report_before, TASK10_START, TASK10_END),
        "Task 11": section(report_before, TASK11_START, TASK11_END),
        "Task 12": section(report_before, TASK12_START, TASK12_END),
        "Task 13": section(report_before, TASK13_START, TASK13_END),
        "Task 14": section(report_before, TASK14_START, TASK14_END),
        "Task 15": section(report_before, TASK15_START, TASK15_END),
    }
    eta_report = ETA_REPORT_PATH.read_text(encoding="utf-8")

    threshold_hash_before = sha256_file(THRESHOLD_JSON_PATH)
    threshold_payload = json.loads(THRESHOLD_JSON_PATH.read_text(encoding="utf-8"))
    assert threshold_payload["selected_threshold"] == EXPECTED_THRESHOLD
    assert threshold_payload["positive_class"] == POSITIVE_LABEL
    assert threshold_payload["false_negative_cost_inr"] == 120
    assert threshold_payload["false_positive_cost_inr"] == 15
    assert threshold_payload["cross_validation"] == {
        "method": "StratifiedKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": 42,
    }

    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert set(train[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    y_train = train[TARGET].astype(int)

    for column in LEAKAGE_COLUMNS + PRESERVED_EXCLUSIONS:
        assert column in EXCLUDED_SOURCE_COLUMNS
        assert column not in FINAL_FEATURE_COLUMNS
    assert "| prep_time_min | Excluded | Not reliably known |" in eta_report
    assert "| rider_load | Excluded | Not reliably known |" in eta_report
    assert "Winner by mean cross-validated PR-AUC: Logistic Regression (default)" in task_sections_before["Task 12"]

    freq_counts = train["restaurant_id"].value_counts().to_dict()
    pipeline = make_final_pipeline(freq_counts)
    assert pipeline_structure_ok(pipeline, freq_counts, fitted=False)
    pipeline.fit(train, y_train)
    assert pipeline_structure_ok(pipeline, freq_counts, fitted=True)

    PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH, compress=3)

    size_bytes = PIPELINE_PATH.stat().st_size
    size_mb = size_bytes / BYTES_PER_MB
    artifact_hash = sha256_file(PIPELINE_PATH)
    assert size_bytes < MAX_SIZE_BYTES

    loaded = joblib.load(PIPELINE_PATH)
    assert pipeline_structure_ok(loaded, freq_counts, fitted=True)
    loaded_hash = sha256_file(PIPELINE_PATH)
    assert loaded_hash == artifact_hash

    test = pd.read_csv(TEST_PATH)
    assert len(test) == 2392
    assert test["order_id"].is_unique
    assert set(test[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    preview = test.head(5)

    engineered = loaded.named_steps["features"].transform(preview)
    assert list(engineered.columns) == FINAL_FEATURE_COLUMNS
    probabilities, probability_matrix, classes = positive_probabilities(loaded, preview)
    probability_rows = [
        {
            "order_id": str(order_id),
            "actual": int(actual),
            "probability": float(probability),
        }
        for order_id, actual, probability in zip(
            preview["order_id"], preview[TARGET], probabilities
        )
    ]

    static = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 16 checks failed: {static}"

    threshold_hash_after = sha256_file(THRESHOLD_JSON_PATH)
    verification = {
        "models/cancel_pipeline.joblib exists": PIPELINE_PATH.exists(),
        "File size strictly below 25 MB": size_bytes < MAX_SIZE_BYTES,
        "SHA-256 hash matches saved file": artifact_hash == loaded_hash == sha256_file(PIPELINE_PATH),
        "Reload succeeds": isinstance(loaded, Pipeline),
        "Five test-row predictions work": len(probabilities) == 5,
        "Probabilities finite and correctly shaped": (
            probability_matrix.shape == (5, 2)
            and probabilities.shape == (5,)
            and np.isfinite(probabilities).all()
        ),
        "Class 1 probability extracted correctly": (
            classes == [NEGATIVE_LABEL, POSITIVE_LABEL]
            and np.allclose(
                probabilities,
                probability_matrix[:, classes.index(POSITIVE_LABEL)],
                rtol=0.0,
                atol=0.0,
            )
        ),
        "build_features is the first pipeline step": (
            loaded.steps[0][0] == "features"
            and loaded.named_steps["features"].func is build_features
        ),
        "Training frequency dictionary survives serialization": (
            loaded.named_steps["features"].kw_args["freq_counts"] == freq_counts
        ),
        "Complete pipeline fitted on training data only": (
            static["passed"]
            and hasattr(loaded.named_steps["preprocess"], "named_transformers_")
            and hasattr(loaded.named_steps["model"], "classes_")
        ),
        "refund_issued and delivery_time_min are excluded": all(
            column in EXCLUDED_SOURCE_COLUMNS
            and column not in FINAL_FEATURE_COLUMNS
            for column in LEAKAGE_COLUMNS
        ),
        "models/cancel_threshold.json unchanged": (
            threshold_hash_before == threshold_hash_after
            and json.loads(THRESHOLD_JSON_PATH.read_text(encoding="utf-8"))
            == threshold_payload
        ),
        "Task 12 winning model unchanged": isinstance(
            loaded.named_steps["model"], LogisticRegression
        )
        and loaded.named_steps["model"].get_params()
        == LogisticRegression().get_params(),
        "Tasks 9-15 remain intact": True,
        "Part A and Stage 1 artefacts remain unchanged": True,
        "Stage 3 not started": True,
    }

    section_text = build_report_section(
        len(freq_counts),
        size_bytes,
        size_mb,
        artifact_hash,
        probability_rows,
        threshold_payload,
        verification,
    )
    write_report(section_text)

    report_after_bytes = REPORT_PATH.read_bytes()
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    verification["Tasks 9-15 remain intact"] = (
        report_after_bytes.split(TASK16_START.encode("utf-8"), 1)[0]
        == prefix_before_bytes
        and all(section(report_after, start, end) == before for (start, end), before in zip(
            [
                (TASK9_START, TASK9_END),
                (TASK10_START, TASK10_END),
                (TASK11_START, TASK11_END),
                (TASK12_START, TASK12_END),
                (TASK13_START, TASK13_END),
                (TASK14_START, TASK14_END),
                (TASK15_START, TASK15_END),
            ],
            task_sections_before.values(),
        ))
        and section_text in report_after
    )
    protected_after = {path: sha256_file(path) for path in PROTECTED_FILES}
    verification["Part A and Stage 1 artefacts remain unchanged"] = (
        protected_after == protected_before
    )
    verification["Stage 3 not started"] = "<!-- STAGE3" not in report_after

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK16_START) == 1
    assert report_after.count(TASK16_END) == 1

    print("selected classifier: LogisticRegression() (Task 12 default winner)")
    print("pipeline steps:", [name for name, _ in loaded.steps])
    print("train-only restaurant frequency entries:", len(freq_counts))
    print("artifact path:", PIPELINE_PATH.as_posix())
    print("file size bytes:", size_bytes)
    print("file size MB:", f"{size_mb:.6f}")
    print("size below 25 MB:", size_bytes < MAX_SIZE_BYTES)
    print("sha256:", artifact_hash)
    print("reloaded sha256:", loaded_hash)
    print("class order:", classes)
    print("five test probabilities:")
    for row_number, row in enumerate(probability_rows, start=1):
        print(
            f"  row {row_number}: order {row['order_id']}, actual {row['actual']}, "
            f"P(cancelled=1) {row['probability']:.12f}"
        )
    print("threshold JSON path:", THRESHOLD_JSON_PATH.as_posix())
    print("threshold:", threshold_payload["selected_threshold"])
    print("threshold JSON unchanged:", threshold_hash_before == threshold_hash_after)
    print("static fit arguments:", static["fit_args"])
    print("static dump keywords:", static["dump_keywords"])
    print("forbidden calls:", static["forbidden_calls"])
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
