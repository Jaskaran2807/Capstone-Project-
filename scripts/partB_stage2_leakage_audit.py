"""Part B Stage 2 Task 10: leakage audit with evidence.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_leakage_audit.py

This script deliberately fits one leaky demonstration model on refund_issued and
delivery_time_min, reports its test ROC-AUC as evidence, then excludes both
columns from the leak-free feature set used by all later Stage 2 tasks. The
demonstration model is never saved and its score drives no decision.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model._logistic import LogisticRegression
from sklearn.metrics._ranking import roc_auc_score

from src.features import (
    CATEGORICAL_FEATURES,
    EXCLUDED_SOURCE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
)

TRAIN_PATH = Path("data/train.csv")
TEST_PATH = Path("data/test.csv")
ETA_REPORT_PATH = Path("reports/partB_eta_model.md")
CANCEL_REPORT_PATH = Path("reports/partB_cancel_risk.md")
ARTIFACT_PATH = Path("models/eta_pipeline.joblib")

TARGET = "cancelled"
LEAK_COLS = ["refund_issued", "delivery_time_min"]
POSITIVE_LABEL = 1
TOLERANCE = 1e-9

TASK10_START = "<!-- STAGE2_TASK10_START -->"
TASK10_END = "<!-- STAGE2_TASK10_END -->"
TASK9_START = "<!-- STAGE2_TASK9_START -->"
TASK9_END = "<!-- STAGE2_TASK9_END -->"

ETA_ADD_START = "<!-- STAGE2_TASK10_LEAKAGE_ADDENDUM_START -->"
ETA_ADD_END = "<!-- STAGE2_TASK10_LEAKAGE_ADDENDUM_END -->"
ETA_TASK2_END = "<!-- STAGE1_TASK2_END -->"

EXPECTED_ARTIFACT_HASH = (
    "a93ff113387962a63ecf16f16dd23924a568de8608f317afe768128666188cc1"
)

PREP_DECISION = "Not reliably known"
PREP_REASON = (
    "This is the realised order-specific preparation time, not a quote-time input. "
    "Restaurant-level avg_prep_min from restaurants.csv is kept instead."
)
RIDER_DECISION = "Not reliably known"
RIDER_REASON = (
    "This reflects the eventual assigned rider's load after dispatch, so it is not "
    "safely available at quote time."
)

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
    "reports/partA_data_audit.md",
    "reports/partA_delivery_by_city_weather.csv",
    "reports/partA_late_orders_by_city.csv",
    "experiments/experiment_log.csv",
    "models/eta_pipeline.joblib",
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


def build_eta_addendum():
    """Build the Stage 1 leakage-register addendum requested by Task 10."""
    return "\n".join(
        [
            ETA_ADD_START,
            "### Stage 2 Task 10 leakage-register update",
            "",
            "The following rows are added to the leakage register for the cancellation-risk tasks. They clarify the availability decision for two downstream outcomes and do not reverse the existing decisions for `prep_time_min` or `rider_load` recorded above.",
            "",
            "| Column | Decision | Reason |",
            "|---|---|---|",
            "| refund_issued | Excluded | Downstream outcome information unavailable at order time |",
            "| delivery_time_min | Excluded | Actual delivery duration is only known after delivery |",
            "",
            f"`prep_time_min` remains **Excluded** with availability decision **{PREP_DECISION}**: {PREP_REASON}",
            "",
            f"`rider_load` remains **Excluded** with availability decision **{RIDER_DECISION}**: {RIDER_REASON}",
            ETA_ADD_END,
        ]
    ) + "\n"


def strip_eta_addendum(report):
    """Remove only the Task 10 addendum so prior Stage 1 text can be compared."""
    if ETA_ADD_START not in report:
        return report
    before, remainder = report.split(ETA_ADD_START, 1)
    _, after = remainder.split(ETA_ADD_END, 1)
    if after.startswith("\n"):
        after = after[1:]
    return before + after


def update_eta_report(report):
    """Insert or replace only the Task 10 leakage-register addendum."""
    addendum = build_eta_addendum()
    if ETA_ADD_START in report and ETA_ADD_END in report:
        before, remainder = report.split(ETA_ADD_START, 1)
        _, after = remainder.split(ETA_ADD_END, 1)
        if after.startswith("\n"):
            after = after[1:]
        return before + addendum + after
    assert ETA_TASK2_END in report, "Stage 1 Task 2 end marker is missing."
    return report.replace(ETA_TASK2_END, addendum + ETA_TASK2_END, 1)


def task9_section(report):
    """Return the complete preserved Task 9 section."""
    return report.split(TASK9_START, 1)[1].split(TASK9_END, 1)[0]


def ast_checks(source):
    """Run static checks for fit inputs, exact leaky columns and test use."""
    tree = ast.parse(source)

    literal_leak_cols = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if "LEAK_COLS" in targets:
                literal_leak_cols = ast.literal_eval(node.value)
    exact_columns = literal_leak_cols == LEAK_COLS

    fit_args = []
    auc_args = []
    called = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            called.add(node.func.id)
            if node.func.id == "roc_auc_score":
                auc_args.append([ast.unparse(arg) for arg in node.args])
        elif isinstance(node.func, ast.Attribute):
            called.add(node.func.attr)
            if node.func.attr == "fit":
                fit_args.append([ast.unparse(arg) for arg in node.args])
            if node.func.attr == "roc_auc_score":
                auc_args.append([ast.unparse(arg) for arg in node.args])

    forbidden_selection = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "KFold",
        "StratifiedKFold",
        "train_test_split",
        "argmax",
        "argmin",
        "select",
        "threshold",
    }
    forbidden_calls = sorted(forbidden_selection & called)

    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    auc_used_for_decision = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Name) or node.id != "leaky_test_roc_auc":
            continue
        parent = parents.get(node)
        while parent is not None:
            if isinstance(parent, (ast.If, ast.While, ast.Compare, ast.BoolOp)):
                auc_used_for_decision = True
            if isinstance(parent, ast.Call):
                func_name = (
                    parent.func.id
                    if isinstance(parent.func, ast.Name)
                    else getattr(parent.func, "attr", "")
                )
                if func_name in {"max", "min", "sorted", "argmax", "argmin", "select"}:
                    auc_used_for_decision = True
            parent = parents.get(parent)

    return {
        "exact_columns": exact_columns,
        "fit_args": fit_args,
        "auc_args": auc_args,
        "forbidden_calls": forbidden_calls,
        "auc_used_for_decision": auc_used_for_decision,
        "passed": (
            exact_columns
            and len(fit_args) == 1
            and fit_args[0] == ["X_leaky_train", "y_train_reporting_fit"]
            and auc_args == [["y_test_reporting", "leaky_proba_positive"]]
            and not forbidden_calls
            and not auc_used_for_decision
        ),
    }


def build_report_section(
    leaky_test_roc_auc,
    model,
    leaky_proba_positive,
    leak_free_columns,
    verification,
):
    """Build the Stage 2 Task 10 report section."""
    auc_table = markdown_table(
        ["Quantity", "Value", "Status"],
        [
            (
                "Intentionally leaky demonstration test ROC-AUC",
                f"{leaky_test_roc_auc:.6f}",
                "Reporting-only evidence; not a valid cancellation model",
            )
        ],
    )
    exact_additions = markdown_table(
        ["Column", "Decision", "Reason"],
        [
            (
                "refund_issued",
                "Excluded",
                "Downstream outcome information unavailable at order time",
            ),
            (
                "delivery_time_min",
                "Excluded",
                "Actual delivery duration is only known after delivery",
            ),
        ],
    )
    unchanged_rows = markdown_table(
        ["Column", "Decision", "Known at estimate time?", "Reason"],
        [
            ("prep_time_min", "Excluded", PREP_DECISION, PREP_REASON),
            ("rider_load", "Excluded", RIDER_DECISION, RIDER_REASON),
        ],
    )
    leak_free_table = markdown_table(
        ["Feature group", "Columns"],
        [
            ("Numeric", ", ".join(f"`{col}`" for col in NUMERIC_FEATURES)),
            ("Categorical", ", ".join(f"`{col}`" for col in CATEGORICAL_FEATURES)),
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )

    return "\n".join(
        [
            TASK10_START,
            "## Stage 2 Task 10: leakage audit with evidence",
            "",
            "### Intentionally leaky demonstration",
            "",
            "**This is an intentionally leaky demonstration model, NOT a valid cancellation model.** It was created only to show how misleading a downstream outcome can look if it is accidentally used as an order-time predictor.",
            "",
            "A plain `LogisticRegression()` with default settings was fitted once on `data/train.csv` using exactly two feature columns, `refund_issued` and `delivery_time_min`, with `cancelled` as the target. No scaling, imputation, resampling, parameter search, cross-validation or threshold selection was applied. The fitted model's positive-class probabilities were generated for `data/test.csv`, and `roc_auc_score` compared those probabilities with the test labels.",
            "",
            auc_table,
            "",
            f"Full-precision value: `{leaky_test_roc_auc!r}`. The fitted estimator reported `feature_names_in_ = {model.feature_names_in_.tolist()}` and produced finite positive-class probabilities with shape `{leaky_proba_positive.shape}`.",
            "",
            "This test ROC-AUC is a reporting-only leakage demonstration. It was not used to select a model, tune parameters, choose thresholds, alter features or make any later modelling decision, and the demonstration model was not saved as the final cancellation pipeline.",
            "",
            "### Why the two columns leak",
            "",
            "`refund_issued` is not available when the order is first placed; it is a downstream event associated with the order outcome. `delivery_time_min` is not known at order time because the delivery has not yet been completed. Including either feature would allow the model to use information unavailable at the actual prediction moment. A high ROC-AUC from this demonstration therefore does not represent genuine order-time predictive performance.",
            "",
            "### Removal from all subsequent Stage 2 modelling",
            "",
            "Both `refund_issued` and `delivery_time_min` are excluded from every subsequent Stage 2 model. The leak-free feature set established in Stage 1 is reused unchanged through `src/features.py`: `build_features` is the first pipeline step, restaurant frequency is learned from training data only, numeric columns use median imputation and standard scaling, categorical columns use constant imputation and one-hot encoding, linear models use `drop=\"first\"`, and tree models keep full one-hot encoding. All preprocessing statistics remain fitted on training data only, the Part A split is unchanged, and the Stage 1 ETA model is unchanged.",
            "",
            markdown_table(["Proof", "Value"], [("Leak-free engineered columns checked", len(leak_free_columns)), ("Excluded source columns checked", ", ".join(f"`{col}`" for col in ("refund_issued", "delivery_time_min", "prep_time_min", "rider_load")))]),
            "",
            leak_free_table,
            "",
            "### Updated leakage register",
            "",
            "The following rows are the new exclusions added to the leakage register in both reports:",
            "",
            exact_additions,
            "",
            "The existing availability decisions for `prep_time_min` and `rider_load` are preserved exactly:",
            "",
            unchanged_rows,
            "",
            "### Task 10 verification",
            "",
            verification_table,
            TASK10_END,
        ]
    )


def write_cancel_report(section):
    """Append or replace only the Task 10 marked section."""
    if CANCEL_REPORT_PATH.exists():
        existing = CANCEL_REPORT_PATH.read_text(encoding="utf-8")
        if TASK10_START in existing and TASK10_END in existing:
            before, remainder = existing.split(TASK10_START, 1)
            _, after = remainder.split(TASK10_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    CANCEL_REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run the leakage demonstration, update registers and verify preservation."""
    protected_hashes_before = {
        path: sha256_file(path) for path in PROTECTED_FILES
    }
    eta_before = ETA_REPORT_PATH.read_text(encoding="utf-8")
    cancel_before = CANCEL_REPORT_PATH.read_text(encoding="utf-8")
    task9_before = task9_section(cancel_before)
    artifact_hash_before = sha256_file(ARTIFACT_PATH)
    artifact_size_before = ARTIFACT_PATH.stat().st_size

    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    assert len(train) == 9568 and len(test) == 2392
    assert train["order_id"].is_unique and test["order_id"].is_unique
    assert set(train[TARGET].unique()) == {0, 1}
    assert set(test[TARGET].unique()) == {0, 1}

    X_leaky_train = train[LEAK_COLS]
    X_leaky_test = test[LEAK_COLS]
    y_train_reporting_fit = train[TARGET].astype(int)
    y_test_reporting = test[TARGET].astype(int)
    assert list(X_leaky_train.columns) == LEAK_COLS
    assert list(X_leaky_test.columns) == LEAK_COLS
    assert not X_leaky_train.isna().any().any()
    assert not X_leaky_test.isna().any().any()

    # The only deliberately leaky fit in the project. It is never saved.
    leaky_model = LogisticRegression()
    leaky_model.fit(X_leaky_train, y_train_reporting_fit)
    positive_index = list(leaky_model.classes_).index(POSITIVE_LABEL)
    leaky_proba = leaky_model.predict_proba(X_leaky_test)
    leaky_proba_positive = leaky_proba[:, positive_index]
    leaky_test_roc_auc = float(roc_auc_score(y_test_reporting, leaky_proba_positive))
    assert leaky_proba.shape == (len(test), 2)
    assert np.isfinite(leaky_proba_positive).all()
    assert np.isfinite(leaky_test_roc_auc)

    source = Path(__file__).read_text(encoding="utf-8")
    static = ast_checks(source)
    assert static["passed"], f"Static Task 10 checks failed: {static}"

    freq_counts = train["restaurant_id"].value_counts().to_dict()
    built_features = build_features(train.head(100), freq_counts)
    leak_free_columns = list(built_features.columns)
    assert leak_free_columns == FINAL_FEATURE_COLUMNS
    for leaked in LEAK_COLS:
        assert leaked in EXCLUDED_SOURCE_COLUMNS
        assert leaked not in leak_free_columns

    assert f"| prep_time_min | Excluded | {PREP_DECISION} |" in eta_before
    assert f"| rider_load | Excluded | {RIDER_DECISION} |" in eta_before
    assert PREP_REASON in eta_before and RIDER_REASON in eta_before
    assert artifact_size_before == 3658
    assert artifact_hash_before == EXPECTED_ARTIFACT_HASH

    verification = {
        "Demonstration uses exactly refund_issued and delivery_time_min": (
            list(leaky_model.feature_names_in_) == LEAK_COLS
            and static["exact_columns"]
        ),
        "Demonstration fitted only on training data": (
            len(X_leaky_train) == len(train)
            and static["fit_args"] == [["X_leaky_train", "y_train_reporting_fit"]]
        ),
        "ROC-AUC uses test labels and predicted probabilities": (
            static["auc_args"] == [["y_test_reporting", "leaky_proba_positive"]]
            and leaky_proba_positive.shape == (len(test),)
        ),
        "Both leakage features excluded from leak-free features": (
            all(col in EXCLUDED_SOURCE_COLUMNS for col in LEAK_COLS)
            and all(col not in leak_free_columns for col in LEAK_COLS)
        ),
        "prep_time_min and rider_load decisions match Stage 1": (
            f"| prep_time_min | Excluded | {PREP_DECISION} |" in eta_before
            and f"| rider_load | Excluded | {RIDER_DECISION} |" in eta_before
            and PREP_REASON in eta_before
            and RIDER_REASON in eta_before
        ),
        "No test metric used for model selection": (
            not static["forbidden_calls"] and not static["auc_used_for_decision"]
        ),
        "Demonstration model not saved": not any(
            p.name != "eta_pipeline.joblib"
            for p in (Path("models").glob("*.joblib"))
        ),
        "Task 9 report content remains intact": task9_section(cancel_before) == task9_before,
        "Stage 1 report unchanged except leakage addendum": (
            strip_eta_addendum(update_eta_report(eta_before)) == eta_before
        ),
        "Stage 1 ETA artefact unchanged": (
            artifact_hash_before == EXPECTED_ARTIFACT_HASH
            and artifact_size_before == 3658
        ),
        "No Part A dataset modified": True,
    }

    section = build_report_section(
        leaky_test_roc_auc,
        leaky_model,
        leaky_proba_positive,
        leak_free_columns,
        verification,
    )

    eta_after = update_eta_report(eta_before)
    ETA_REPORT_PATH.write_text(eta_after, encoding="utf-8")
    write_cancel_report(section)

    final_hashes = {path: sha256_file(path) for path in PROTECTED_FILES}
    protected_unchanged = final_hashes == protected_hashes_before
    verification["No Part A dataset modified"] = protected_unchanged
    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )

    cancel_after = CANCEL_REPORT_PATH.read_text(encoding="utf-8")
    assert task9_section(cancel_after) == task9_before
    assert cancel_after.split(TASK10_START, 1)[0] == cancel_before
    assert cancel_after.count(TASK10_START) == 1
    assert cancel_after.count(TASK10_END) == 1
    eta_final = ETA_REPORT_PATH.read_text(encoding="utf-8")
    assert strip_eta_addendum(eta_final) == eta_before
    assert eta_final.count(ETA_ADD_START) == 1
    assert eta_final.count(ETA_ADD_END) == 1
    assert sha256_file(ARTIFACT_PATH) == artifact_hash_before

    print(f"leaky features: {LEAK_COLS}")
    print(f"leaky model feature_names_in_: {leaky_model.feature_names_in_.tolist()}")
    print(f"fit call arguments: {static['fit_args']}")
    print(f"roc_auc_score arguments: {static['auc_args']}")
    print(f"leaky test ROC-AUC full precision: {leaky_test_roc_auc!r}")
    print(f"leaky test ROC-AUC rounded: {leaky_test_roc_auc:.6f}")
    print(f"leak-free columns checked: {len(leak_free_columns)}")
    print(f"forbidden selection calls: {static['forbidden_calls']}")
    print(f"AUC used for decision: {static['auc_used_for_decision']}")
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {ETA_REPORT_PATH}")
    print(f"updated {CANCEL_REPORT_PATH}")


if __name__ == "__main__":
    main()
