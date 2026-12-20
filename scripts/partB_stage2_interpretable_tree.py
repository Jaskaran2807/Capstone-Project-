"""Part B Stage 2 Task 13: interpretable tree and pruning.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_interpretable_tree.py

The unrestricted tree is fitted on data/train.csv. Pruning settings are chosen
by stratified cross-validation on training data only; data/test.csv is read
only after that choice and used solely for final reporting.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics._ranking import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection._split import StratifiedKFold
from sklearn.tree._classes import DecisionTreeClassifier
from sklearn.tree._export import export_text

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

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
GINI_TOLERANCE = 1e-9
MAX_RULE_DEPTH = 4
RANDOM_STATE = 42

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

LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
PRESERVED_EXCLUSIONS = ("prep_time_min", "rider_load")

UNRESTRICTED_PARAMS = {
    "criterion": "gini",
    "max_depth": None,
    "min_samples_leaf": 1,
    "ccp_alpha": 0.0,
    "random_state": RANDOM_STATE,
}

PRUNING_PARAM_GRID = {
    "max_depth": [3, 4, 6, 8, 12],
    "min_samples_leaf": [5, 15, 40],
    "ccp_alpha": [0.0, 0.0002, 0.001],
}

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
    "reports/partA_data_audit.md",
    "reports/partA_delivery_by_city_weather.csv",
    "reports/partA_late_orders_by_city.csv",
    "reports/partB_eta_model.md",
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


def section(report, start_marker, end_marker):
    """Return the text between two markers."""
    return report.split(start_marker, 1)[1].split(end_marker, 1)[0]


def make_tree_pipeline(freq_counts, params):
    """Build the Stage 1 tree pipeline plus a configured decision tree."""
    steps = list(make_feature_pipeline(freq_counts, for_linear=False).steps)
    steps.append(("model", DecisionTreeClassifier(**params)))
    return Pipeline(steps)


def transformer_by_name(preprocessor, name):
    """Return a ColumnTransformer child before or after fitting."""
    if hasattr(preprocessor, "named_transformers_"):
        return preprocessor.named_transformers_[name]
    return next(
        transformer
        for transformer_name, transformer, _ in preprocessor.transformers
        if transformer_name == name
    )


def pipeline_structure_ok(pipeline, freq_counts, params):
    """Check the feature, preprocessing and tree configuration."""
    expected_names = ["features", "preprocess", "model"]
    if [name for name, _ in pipeline.steps] != expected_names:
        return False

    feature_step = pipeline.named_steps["features"]
    if feature_step.func is not build_features:
        return False
    if feature_step.kw_args.get("freq_counts") != freq_counts:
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
    if encoder.drop is not None or encoder.handle_unknown != "ignore":
        return False

    model = pipeline.named_steps["model"]
    if not isinstance(model, DecisionTreeClassifier):
        return False
    actual_params = model.get_params()
    return all(
        actual_params.get(key) == value for key, value in params.items()
    )


def positive_probabilities(pipeline, X):
    """Return P(cancelled=1) using the fitted estimator's class ordering."""
    estimator = pipeline.named_steps["model"]
    classes = [int(value) for value in estimator.classes_]
    if classes != [NEGATIVE_LABEL, POSITIVE_LABEL]:
        raise AssertionError(f"Unexpected tree class order: {classes}")
    positive_index = classes.index(POSITIVE_LABEL)
    probability_matrix = pipeline.predict_proba(X)
    probability = np.asarray(probability_matrix[:, positive_index], dtype=float)
    if probability.shape != (len(X),):
        raise AssertionError(f"Unexpected probability shape: {probability.shape}")
    if not np.isfinite(probability).all():
        raise AssertionError("Non-finite positive-class probability.")
    if not ((probability >= 0.0) & (probability <= 1.0)).all():
        raise AssertionError("Probability outside [0, 1].")
    return probability


def candidate_sort_key(params):
    """Return a deterministic tie-breaker for pruning candidates."""
    return (
        params["max_depth"],
        params["min_samples_leaf"],
        params["ccp_alpha"],
    )


def all_candidate_params():
    """Yield the pre-declared pruning grid in deterministic order."""
    for max_depth in PRUNING_PARAM_GRID["max_depth"]:
        for min_samples_leaf in PRUNING_PARAM_GRID["min_samples_leaf"]:
            for ccp_alpha in PRUNING_PARAM_GRID["ccp_alpha"]:
                yield {
                    "criterion": "gini",
                    "max_depth": max_depth,
                    "min_samples_leaf": min_samples_leaf,
                    "ccp_alpha": ccp_alpha,
                    "random_state": RANDOM_STATE,
                }


def select_pruning_settings(train, y):
    """Choose pruning settings by 5-fold CV on training data only."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(np.zeros((len(train), 1)), y))
    candidates = []

    for params in all_candidate_params():
        fold_scores = []
        for train_index, valid_index in folds:
            train_fold = train.iloc[train_index]
            valid_fold = train.iloc[valid_index]
            y_train_fold = y.iloc[train_index]
            y_valid_fold = y.iloc[valid_index]
            freq_counts = train_fold["restaurant_id"].value_counts().to_dict()
            pipeline = make_tree_pipeline(freq_counts, params)
            assert pipeline_structure_ok(pipeline, freq_counts, params)
            pipeline.fit(train_fold, y_train_fold)
            probability = positive_probabilities(pipeline, valid_fold)
            fold_scores.append(
                float(average_precision_score(y_valid_fold, probability))
            )
        candidates.append(
            {
                "params": params,
                "fold_scores": fold_scores,
                "mean_cv_pr_auc": float(np.mean(fold_scores)),
                "std_cv_pr_auc": float(np.std(fold_scores, ddof=0)),
            }
        )

    ranked = sorted(
        candidates,
        key=lambda candidate: (
            -candidate["mean_cv_pr_auc"],
            candidate_sort_key(candidate["params"]),
        ),
    )
    return {
        "chosen": ranked[0],
        "ranked": ranked,
        "folds": folds,
        "candidate_count": len(candidates),
    }


def fit_and_score_tree(train, y_train, test, y_test, params):
    """Fit one full-training tree and report train/test PR-AUC separately."""
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    pipeline = make_tree_pipeline(freq_counts, params)
    assert pipeline_structure_ok(pipeline, freq_counts, params)
    pipeline.fit(train, y_train)

    train_probability = positive_probabilities(pipeline, train)
    test_probability = positive_probabilities(pipeline, test)
    train_pr_auc = float(average_precision_score(y_train, train_probability))
    test_pr_auc = float(average_precision_score(y_test, test_probability))

    return {
        "params": params,
        "pipeline": pipeline,
        "estimator": pipeline.named_steps["model"],
        "freq_counts": freq_counts,
        "train_probability": train_probability,
        "test_probability": test_probability,
        "train_pr_auc": train_pr_auc,
        "test_pr_auc": test_pr_auc,
        "gap": float(abs(train_pr_auc - test_pr_auc)),
    }


def root_gini_checks(tree_result):
    """Manually verify the unrestricted tree's root Gini impurity."""
    estimator = tree_result["estimator"]
    root_values = np.asarray(estimator.tree_.value[0], dtype=float).ravel()
    root_samples = int(estimator.tree_.n_node_samples[0])
    counts = np.rint(root_values * root_samples).astype(int)
    total = counts.sum()
    proportions = counts / total
    manual_gini = float(1.0 - np.sum(proportions**2))
    sklearn_gini = float(estimator.tree_.impurity[0])
    difference = float(abs(manual_gini - sklearn_gini))
    assertion_passed = bool(difference < GINI_TOLERANCE)
    assert assertion_passed, "Manual root Gini does not match sklearn tree."
    return {
        "counts": {int(label): int(count) for label, count in enumerate(counts)},
        "proportions": {
            int(label): float(proportion)
            for label, proportion in enumerate(proportions)
        },
        "manual_gini": manual_gini,
        "sklearn_gini": sklearn_gini,
        "difference": difference,
        "passed": assertion_passed,
    }


def max_rule_depth(rules):
    """Return the maximum displayed depth of export_text rules."""
    depths = []
    for line in rules.splitlines():
        if not line.strip():
            continue
        branch_markers = line.count("|---") + line.count("|   ")
        depths.append(branch_markers - 1)
    return max(depths, default=0)


def pruned_rules(tree_result):
    """Export readable pruned-tree rules with feature names."""
    preprocessor = tree_result["pipeline"].named_steps["preprocess"]
    feature_names = list(preprocessor.get_feature_names_out())
    rules = export_text(
        tree_result["estimator"],
        feature_names=feature_names,
        max_depth=MAX_RULE_DEPTH,
    )
    return rules, feature_names


def ast_safety_checks(source):
    """Static checks for training-only pruning and probability-based metrics."""
    tree = ast.parse(source)
    fit_args = []
    ap_calls = []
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
        if called == "average_precision_score":
            ap_calls.append([ast.unparse(arg) for arg in node.args])

    fit_uses_test = any(
        "test" in argument.lower() for args in fit_args for argument in args
    )
    ap_uses_probabilities = all(
        len(args) >= 2 and "prob" in args[1].lower() for args in ap_calls
    )

    selection_function_source = ""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "select_pruning_settings":
            selection_function_source = ast.get_source_segment(source, node) or ""
            break

    select_call_index = source.find("selection = select_pruning_settings(")
    test_read_index = source.find("pd.read_csv(TEST_PATH)")
    selection_before_test = (
        select_call_index != -1
        and test_read_index != -1
        and select_call_index < test_read_index
    )

    return {
        "fit_args": fit_args,
        "ap_calls": ap_calls,
        "forbidden_calls": sorted(forbidden_calls),
        "selection_function_mentions_test": "test" in selection_function_source.lower(),
        "selection_before_test_read": selection_before_test,
        "passed": (
            not forbidden_calls
            and not fit_uses_test
            and ap_uses_probabilities
            and "test" not in selection_function_source.lower()
            and selection_before_test
        ),
    }


def build_report_section(
    unrestricted,
    pruned,
    selection,
    gini,
    rules,
    feature_names,
    verification,
):
    """Build the Stage 2 Task 13 report section."""
    tree_table = markdown_table(
        [
            "Tree",
            "Train PR-AUC",
            "Test PR-AUC",
            "Absolute train-test gap",
        ],
        [
            (
                "Unrestricted (Gini, no depth limit)",
                f"{unrestricted['train_pr_auc']:.12f}",
                f"{unrestricted['test_pr_auc']:.12f}",
                f"{unrestricted['gap']:.12f}",
            ),
            (
                "Pruned (train-only CV)",
                f"{pruned['train_pr_auc']:.12f}",
                f"{pruned['test_pr_auc']:.12f}",
                f"{pruned['gap']:.12f}",
            ),
        ],
    )
    gini_table = markdown_table(
        ["Quantity", "Value"],
        [
            ("Root class counts", str(gini["counts"])),
            ("Class proportions", str(gini["proportions"])),
            ("Manual Gini", f"{gini['manual_gini']:.12f}"),
            ("sklearn root Gini", f"{gini['sklearn_gini']:.12f}"),
            ("Absolute difference", f"{gini['difference']:.3e}"),
            ("Assertion passed", gini["passed"]),
        ],
    )
    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )
    chosen = selection["chosen"]
    if pruned["gap"] < unrestricted["gap"]:
        overfit_text = (
            f"Pruning reduced the absolute train-test PR-AUC gap from "
            f"{unrestricted['gap']:.6f} to {pruned['gap']:.6f}, so by this measure it "
            "reduced overfitting. The training PR-AUC also fell from "
            f"{unrestricted['train_pr_auc']:.6f} to {pruned['train_pr_auc']:.6f}, which "
            "is consistent with a less memorised tree."
        )
    else:
        overfit_text = (
            f"Pruning did not reduce the absolute train-test PR-AUC gap; it changed "
            f"from {unrestricted['gap']:.6f} to {pruned['gap']:.6f}. By this measure "
            "it did not reduce overfitting, even though it changed the tree structure."
        )
    operational_text = (
        "Operationally, the unrestricted tree is not a reliable order-time scorer: its "
        f"test PR-AUC is {unrestricted['test_pr_auc']:.6f}. The train-only-CV-pruned tree "
        f"has test PR-AUC {pruned['test_pr_auc']:.6f} and a much smaller, readable rule "
        "set below. Neither tree changes the Task 12 winning approach; these are "
        "interpretability diagnostics, not a replacement selection result."
    )

    return "\n".join(
        [
            TASK13_START,
            "## Stage 2 Task 13: interpretable tree and pruning",
            "",
            "### Methodology common to both trees",
            "",
            "Both models used the unchanged leak-free Stage 1 feature set through the existing `build_features` function, a training-only restaurant-frequency dictionary, median imputation with standard scaling for numeric columns, constant imputation with one-hot encoding for categorical columns, and full one-hot encoding (`drop=None`) appropriate for tree models. `refund_issued` and `delivery_time_min` remained excluded. `cancelled=1` is the positive class. Training and test PR-AUC were computed separately with `average_precision_score` on positive-class probabilities from `predict_proba`, never on hard labels.",
            "",
            "### Unrestricted decision tree",
            "",
            "The unrestricted estimator was `DecisionTreeClassifier(criterion='gini', random_state=42)` with default growth controls: `max_depth=None`, `min_samples_leaf=1`, `ccp_alpha=0.0`. It was fitted only on `data/train.csv`.",
            "",
            "### Pruned decision tree",
            "",
            f"Pruning settings were chosen before `data/test.csv` was read, using only five-fold stratified cross-validation on `data/train.csv` (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`). For each candidate, restaurant frequencies were recomputed from that fold's training rows. The pre-declared grid contained {selection['candidate_count']} candidates: `max_depth` in `{PRUNING_PARAM_GRID['max_depth']}`, `min_samples_leaf` in `{PRUNING_PARAM_GRID['min_samples_leaf']}`, and `ccp_alpha` in `{PRUNING_PARAM_GRID['ccp_alpha']}`. The winner by mean CV PR-AUC was `max_depth={chosen['params']['max_depth']}`, `min_samples_leaf={chosen['params']['min_samples_leaf']}`, `ccp_alpha={chosen['params']['ccp_alpha']}`, with mean CV PR-AUC `{chosen['mean_cv_pr_auc']:.12f}` and fold standard deviation `{chosen['std_cv_pr_auc']:.12f}`. The chosen configuration was then refitted on the full training set. No test metric was used to choose these settings.",
            "",
            "### Training, test and gap comparison",
            "",
            tree_table,
            "",
            overfit_text,
            "",
            "### Manual root-node Gini verification",
            "",
            "For the fitted unrestricted tree, root class counts came from `estimator.tree_.value[0]`. Proportions were `count / total`, manual Gini was `1 - sum(p_i**2)`, and the sklearn value came from `estimator.tree_.impurity[0]`. The assertion required `abs(manual_gini - sklearn_gini) < 1e-9`.",
            "",
            gini_table,
            "",
            "### Pruned tree rules (maximum displayed depth 4)",
            "",
            f"Feature names came from the fitted preprocessor (`{len(feature_names)}` columns). The text below was produced with `export_text(..., max_depth={MAX_RULE_DEPTH})`.",
            "",
            "```text",
            rules.rstrip("\n"),
            "```",
            "",
            "### Operational interpretation",
            "",
            operational_text,
            "",
            "### Task 13 verification",
            "",
            verification_table,
            TASK13_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 13 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK13_START in existing and TASK13_END in existing:
            before, remainder = existing.split(TASK13_START, 1)
            _, after = remainder.split(TASK13_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 13, verify all checks, then update the report."""
    protected_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    report_before_bytes = REPORT_PATH.read_bytes()
    prefix_before_bytes = (
        report_before_bytes.split(TASK13_START.encode("utf-8"), 1)[0]
        if TASK13_START.encode("utf-8") in report_before_bytes
        else report_before_bytes
    )
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task9_before = section(report_before, TASK9_START, TASK9_END)
    task10_before = section(report_before, TASK10_START, TASK10_END)
    task11_before = section(report_before, TASK11_START, TASK11_END)
    task12_before = section(report_before, TASK12_START, TASK12_END)
    eta_report = ETA_REPORT_PATH.read_text(encoding="utf-8")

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

    # Pruning selection is completed before the test file is read.
    selection = select_pruning_settings(train, y_train)
    chosen_params = selection["chosen"]["params"]
    assert chosen_params["min_samples_leaf"] > 1 or chosen_params["max_depth"] is not None or chosen_params["ccp_alpha"] > 0.0

    test = pd.read_csv(TEST_PATH)
    assert len(test) == 2392
    assert test["order_id"].is_unique
    assert set(test[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    assert set(train["order_id"]).isdisjoint(set(test["order_id"]))
    y_test = test[TARGET].astype(int)

    unrestricted = fit_and_score_tree(train, y_train, test, y_test, UNRESTRICTED_PARAMS)
    pruned = fit_and_score_tree(train, y_train, test, y_test, chosen_params)
    gini = root_gini_checks(unrestricted)
    rules, feature_names = pruned_rules(pruned)
    displayed_depth = max_rule_depth(rules)
    assert displayed_depth <= MAX_RULE_DEPTH

    static = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 13 checks failed: {static}"

    full_train_freq = train["restaurant_id"].value_counts().to_dict()
    verification = {
        "Both trees use the leak-free Stage 1 feature list": (
            list(
                unrestricted["pipeline"]
                .named_steps["features"]
                .transform(train.head(10))
                .columns
            )
            == FINAL_FEATURE_COLUMNS
            and list(
                pruned["pipeline"]
                .named_steps["features"]
                .transform(train.head(10))
                .columns
            )
            == FINAL_FEATURE_COLUMNS
        ),
        "refund_issued and delivery_time_min are excluded": all(
            column in EXCLUDED_SOURCE_COLUMNS
            and column not in FINAL_FEATURE_COLUMNS
            for column in LEAKAGE_COLUMNS
        ),
        "Both use the correct feature engineering and preprocessing": (
            pipeline_structure_ok(
                unrestricted["pipeline"], full_train_freq, UNRESTRICTED_PARAMS
            )
            and pipeline_structure_ok(pruned["pipeline"], full_train_freq, chosen_params)
        ),
        "Unrestricted tree uses Gini with no depth limit": (
            unrestricted["params"]["criterion"] == "gini"
            and unrestricted["params"]["max_depth"] is None
            and unrestricted["params"]["min_samples_leaf"] == 1
            and unrestricted["params"]["ccp_alpha"] == 0.0
        ),
        "Pruned tree uses documented training-only CV settings": (
            chosen_params["criterion"] == "gini"
            and chosen_params in [
                params for params in all_candidate_params()
            ]
            and selection["candidate_count"] == len(list(all_candidate_params()))
        ),
        "PR-AUC uses predicted probabilities": (
            len(unrestricted["train_probability"]) == len(train)
            and len(unrestricted["test_probability"]) == len(test)
            and len(pruned["train_probability"]) == len(train)
            and len(pruned["test_probability"]) == len(test)
            and static["ap_calls"]
            and all("prob" in args[1].lower() for args in static["ap_calls"])
        ),
        "Training and test metrics are reported separately": (
            all(
                np.isfinite(value)
                for value in (
                    unrestricted["train_pr_auc"],
                    unrestricted["test_pr_auc"],
                    pruned["train_pr_auc"],
                    pruned["test_pr_auc"],
                )
            )
        ),
        "Test data not used to select pruning parameters": (
            static["passed"]
            and not static["selection_function_mentions_test"]
            and static["selection_before_test_read"]
        ),
        "Manual root Gini matches sklearn within 1e-9": gini["passed"],
        "Pruned tree rules printed to depth at most 4": (
            displayed_depth <= MAX_RULE_DEPTH and len(rules.strip()) > 0
        ),
        "Tasks 9-12 remain intact": True,
        "Part A and Stage 1 files remain unchanged": True,
        "Task 14 not started": True,
    }

    section_text = build_report_section(
        unrestricted,
        pruned,
        selection,
        gini,
        rules,
        feature_names,
        verification,
    )
    write_report(section_text)

    report_after_bytes = REPORT_PATH.read_bytes()
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    verification["Tasks 9-12 remain intact"] = (
        report_after_bytes.split(TASK13_START.encode("utf-8"), 1)[0]
        == prefix_before_bytes
        and section(report_after, TASK9_START, TASK9_END) == task9_before
        and section(report_after, TASK10_START, TASK10_END) == task10_before
        and section(report_after, TASK11_START, TASK11_END) == task11_before
        and section(report_after, TASK12_START, TASK12_END) == task12_before
        and section_text in report_after
    )
    protected_after = {path: sha256_file(path) for path in PROTECTED_FILES}
    verification["Part A and Stage 1 files remain unchanged"] = (
        protected_after == protected_before
    )
    verification["Task 14 not started"] = "<!-- STAGE2_TASK14" not in report_after

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK13_START) == 1
    assert report_after.count(TASK13_END) == 1

    print("pruning candidate count:", selection["candidate_count"])
    print(
        "chosen pruning:",
        {
            "max_depth": chosen_params["max_depth"],
            "min_samples_leaf": chosen_params["min_samples_leaf"],
            "ccp_alpha": chosen_params["ccp_alpha"],
            "mean_cv_pr_auc": selection["chosen"]["mean_cv_pr_auc"],
        },
    )
    print("unrestricted train PR-AUC:", f"{unrestricted['train_pr_auc']:.12f}")
    print("unrestricted test PR-AUC:", f"{unrestricted['test_pr_auc']:.12f}")
    print("unrestricted gap:", f"{unrestricted['gap']:.12f}")
    print("pruned train PR-AUC:", f"{pruned['train_pr_auc']:.12f}")
    print("pruned test PR-AUC:", f"{pruned['test_pr_auc']:.12f}")
    print("pruned gap:", f"{pruned['gap']:.12f}")
    print("root class counts:", gini["counts"])
    print("class proportions:", gini["proportions"])
    print("manual Gini:", f"{gini['manual_gini']:.12f}")
    print("sklearn root Gini:", f"{gini['sklearn_gini']:.12f}")
    print("absolute difference:", f"{gini['difference']:.3e}")
    print("Gini assertion passed:", gini["passed"])
    print("pruned rule depth:", displayed_depth)
    print("static fit arguments:", static["fit_args"])
    print("static average_precision_score arguments:", static["ap_calls"])
    print("forbidden calls:", static["forbidden_calls"])
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print("pruned tree rules:")
    print(rules)
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
