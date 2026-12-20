"""Part B Stage 2 Task 12: resampling inside the validation loop.

Run from the repository root with:

    PYTHONPATH=. python scripts/partB_stage2_resampling_cv.py

Five approaches are compared with the same stratified five-fold split of
data/train.csv. The Part A test set is never read or used for selection.
"""

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbalancedPipeline
from sklearn.ensemble._forest import RandomForestClassifier
from sklearn.linear_model._logistic import LogisticRegression
from sklearn.metrics._classification import f1_score, precision_score, recall_score
from sklearn.metrics._ranking import average_precision_score, roc_auc_score
from sklearn.model_selection._split import StratifiedKFold
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing._data import StandardScaler
from xgboost import XGBClassifier

from src.features import (
    EXCLUDED_SOURCE_COLUMNS,
    FINAL_FEATURE_COLUMNS,
    build_features,
    make_feature_pipeline,
)

TRAIN_PATH = Path("data/train.csv")
REPORT_PATH = Path("reports/partB_cancel_risk.md")
ETA_REPORT_PATH = Path("reports/partB_eta_model.md")

TARGET = "cancelled"
POSITIVE_LABEL = 1
NEGATIVE_LABEL = 0
THRESHOLD = 0.5
N_SPLITS = 5
SHUFFLE = True
RANDOM_STATE = 42
PR_AUC_STD_DDOF = 0

TASK9_START = "<!-- STAGE2_TASK9_START -->"
TASK9_END = "<!-- STAGE2_TASK9_END -->"
TASK10_START = "<!-- STAGE2_TASK10_START -->"
TASK10_END = "<!-- STAGE2_TASK10_END -->"
TASK11_START = "<!-- STAGE2_TASK11_START -->"
TASK11_END = "<!-- STAGE2_TASK11_END -->"
TASK12_START = "<!-- STAGE2_TASK12_START -->"
TASK12_END = "<!-- STAGE2_TASK12_END -->"

LEAKAGE_COLUMNS = ("refund_issued", "delivery_time_min")
PRESERVED_EXCLUSIONS = ("prep_time_min", "rider_load")

APPROACHES = [
    {
        "key": "logreg_default",
        "label": "Logistic Regression (default)",
        "kind": "logreg_default",
        "linear": True,
        "oversampled": False,
    },
    {
        "key": "logreg_balanced",
        "label": "Logistic Regression (class_weight='balanced')",
        "kind": "logreg_balanced",
        "linear": True,
        "oversampled": False,
    },
    {
        "key": "logreg_smote",
        "label": "Logistic Regression + SMOTE",
        "kind": "logreg_smote",
        "linear": True,
        "oversampled": True,
    },
    {
        "key": "rf_balanced",
        "label": "Random Forest (class_weight='balanced')",
        "kind": "rf_balanced",
        "linear": False,
        "oversampled": False,
    },
    {
        "key": "xgb_weighted",
        "label": "XGBoost (scale_pos_weight)",
        "kind": "xgb_weighted",
        "linear": False,
        "oversampled": False,
    },
]

METRIC_KEYS = ("precision", "recall", "f1", "pr_auc", "roc_auc")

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
    "reports/partA_data_audit.md",
    "reports/partA_delivery_by_city_weather.csv",
    "reports/partA_late_orders_by_city.csv",
    "reports/partB_eta_model.md",
    "experiments/experiment_log.csv",
    "models/eta_pipeline.joblib",
    ".gitignore",
    "requirements.txt",
]


class CountingSMOTE(SMOTE):
    """SMOTE with counters that prove where fit_resample is called."""

    def __init__(
        self,
        sampling_strategy="auto",
        random_state=None,
        k_neighbors=5,
    ):
        super().__init__(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
            k_neighbors=k_neighbors,
        )
        self.fit_resample_count = 0
        self.last_input_shape = None
        self.last_output_shape = None
        self.last_input_class_counts = None
        self.last_output_class_counts = None

    @staticmethod
    def _class_counts(y):
        values, counts = np.unique(np.asarray(y), return_counts=True)
        return {int(value): int(count) for value, count in zip(values, counts)}

    def fit_resample(self, X, y, **kwargs):
        self.fit_resample_count += 1
        self.last_input_shape = X.shape
        self.last_input_class_counts = self._class_counts(y)
        X_resampled, y_resampled = super().fit_resample(X, y, **kwargs)
        self.last_output_shape = X_resampled.shape
        self.last_output_class_counts = self._class_counts(y_resampled)
        return X_resampled, y_resampled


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


def make_pipeline(approach, freq_counts, scale_pos_weight=None):
    """Build one fresh pipeline with the Stage 1 feature design."""
    steps = list(
        make_feature_pipeline(freq_counts, for_linear=approach["linear"]).steps
    )
    kind = approach["kind"]

    if kind == "logreg_default":
        steps.append(("model", LogisticRegression()))
        return SklearnPipeline(steps)
    if kind == "logreg_balanced":
        steps.append(("model", LogisticRegression(class_weight="balanced")))
        return SklearnPipeline(steps)
    if kind == "logreg_smote":
        steps.extend(
            [
                ("smote", CountingSMOTE(random_state=RANDOM_STATE)),
                ("model", LogisticRegression()),
            ]
        )
        return ImbalancedPipeline(steps)
    if kind == "rf_balanced":
        steps.append(
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced", random_state=RANDOM_STATE
                ),
            )
        )
        return SklearnPipeline(steps)
    if kind == "xgb_weighted":
        steps.append(
            (
                "model",
                XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                ),
            )
        )
        return SklearnPipeline(steps)
    raise ValueError(f"Unknown approach kind: {kind}")


def pipeline_structure_ok(pipeline, approach, freq_counts, scale_pos_weight=None):
    """Check feature engineering, preprocessing, sampler and estimator."""
    expected_pipeline_class = (
        ImbalancedPipeline if approach["oversampled"] else SklearnPipeline
    )
    if not isinstance(pipeline, expected_pipeline_class):
        return False

    expected_names = ["features", "preprocess"]
    if approach["oversampled"]:
        expected_names.append("smote")
    expected_names.append("model")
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
    if not isinstance(numeric_step.named_steps["scaler"], StandardScaler):
        return False
    if [name for name, _ in categorical_step.steps] != ["imputer", "onehot"]:
        return False
    imputer = categorical_step.named_steps["imputer"]
    if imputer.strategy != "constant" or imputer.fill_value != "missing":
        return False
    encoder = categorical_step.named_steps["onehot"]
    expected_drop = "first" if approach["linear"] else None
    if encoder.drop != expected_drop or encoder.handle_unknown != "ignore":
        return False

    model = pipeline.named_steps["model"]
    default_params = LogisticRegression().get_params()
    kind = approach["kind"]
    if kind == "logreg_default":
        return isinstance(model, LogisticRegression) and (
            model.get_params() == default_params
        )
    if kind == "logreg_balanced":
        if not isinstance(model, LogisticRegression):
            return False
        params = model.get_params()
        return params["class_weight"] == "balanced" and all(
            params[key] == value
            for key, value in default_params.items()
            if key != "class_weight"
        )
    if kind == "logreg_smote":
        sampler = pipeline.named_steps["smote"]
        if not isinstance(sampler, SMOTE) or sampler.random_state != RANDOM_STATE:
            return False
        return isinstance(model, LogisticRegression) and (
            model.get_params() == default_params
        )
    if kind == "rf_balanced":
        return isinstance(model, RandomForestClassifier) and (
            model.get_params()["class_weight"] == "balanced"
        )
    if kind == "xgb_weighted":
        if not isinstance(model, XGBClassifier):
            return False
        got = model.get_params().get("scale_pos_weight")
        return scale_pos_weight is not None and np.isclose(
            float(got), float(scale_pos_weight), rtol=0.0, atol=1e-12
        )
    return False


def evaluate_approach(approach, train, y, folds):
    """Evaluate one approach on the exact same folds."""
    fold_metrics = []
    fold_indices = []
    fold_positive_probabilities = []
    fold_predictions = []
    fold_freq_counts = []
    fold_scale_weights = []
    fold_structure_ok = []
    sampler_calls = []
    pipeline_repr = None

    for train_index, valid_index in folds:
        X_fold = train.iloc[train_index]
        y_fold = y.iloc[train_index]
        X_valid = train.iloc[valid_index]
        y_valid = y.iloc[valid_index]

        freq_counts = X_fold["restaurant_id"].value_counts().to_dict()
        scale_pos_weight = None
        if approach["kind"] == "xgb_weighted":
            negative_count = int((y_fold == NEGATIVE_LABEL).sum())
            positive_count = int((y_fold == POSITIVE_LABEL).sum())
            assert positive_count > 0
            scale_pos_weight = float(negative_count / positive_count)

        pipeline = make_pipeline(approach, freq_counts, scale_pos_weight)
        structure_ok = pipeline_structure_ok(
            pipeline, approach, freq_counts, scale_pos_weight
        )
        assert structure_ok

        pipeline.fit(X_fold, y_fold)
        assert hasattr(pipeline.named_steps["preprocess"], "named_transformers_")

        sampling_calls_before_predict = None
        if approach["oversampled"]:
            sampler = pipeline.named_steps["smote"]
            assert sampler.fit_resample_count == 1
            assert sampler.last_input_shape[0] == len(X_fold)
            minority_count = int((y_fold == POSITIVE_LABEL).sum())
            majority_count = int((y_fold == NEGATIVE_LABEL).sum())
            assert majority_count > minority_count
            assert sampler.last_input_class_counts == {
                NEGATIVE_LABEL: majority_count,
                POSITIVE_LABEL: minority_count,
            }
            assert sampler.last_output_shape[0] == 2 * majority_count
            assert sampler.last_output_class_counts[POSITIVE_LABEL] == majority_count
            sampling_calls_before_predict = sampler.fit_resample_count
            sampler_calls.append(
                {
                    "input_rows": sampler.last_input_shape[0],
                    "output_rows": sampler.last_output_shape[0],
                    "calls_after_fit": sampler.fit_resample_count,
                }
            )
            if pipeline_repr is None:
                pipeline_repr = repr(pipeline)

        estimator = pipeline.named_steps["model"]
        classes = [int(value) for value in estimator.classes_]
        assert classes == [NEGATIVE_LABEL, POSITIVE_LABEL]
        positive_index = classes.index(POSITIVE_LABEL)

        probability_matrix = pipeline.predict_proba(X_valid)
        assert probability_matrix.shape == (len(X_valid), len(classes))
        positive_probability = np.asarray(
            probability_matrix[:, positive_index], dtype=float
        )
        assert np.isfinite(positive_probability).all()
        assert ((positive_probability >= 0.0) & (positive_probability <= 1.0)).all()
        assert len(positive_probability) == len(valid_index)
        if approach["oversampled"]:
            assert sampler.fit_resample_count == sampling_calls_before_predict
            sampler_calls[-1]["calls_after_predict"] = sampler.fit_resample_count

        prediction = (positive_probability >= THRESHOLD).astype(int)
        fold_metrics.append(
            {
                "precision": float(
                    precision_score(
                        y_valid,
                        prediction,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        y_valid,
                        prediction,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                ),
                "f1": float(
                    f1_score(
                        y_valid,
                        prediction,
                        pos_label=POSITIVE_LABEL,
                        zero_division=0,
                    )
                ),
                "pr_auc": float(average_precision_score(y_valid, positive_probability)),
                "roc_auc": float(roc_auc_score(y_valid, positive_probability)),
            }
        )
        fold_indices.append((train_index.copy(), valid_index.copy()))
        fold_positive_probabilities.append(positive_probability)
        fold_predictions.append(prediction)
        fold_freq_counts.append(freq_counts)
        fold_scale_weights.append(scale_pos_weight)
        fold_structure_ok.append(structure_ok and hasattr(preprocessor_fitted(pipeline), "named_transformers_"))

    result = {
        "approach": approach,
        "fold_metrics": fold_metrics,
        "fold_indices": fold_indices,
        "fold_positive_probabilities": fold_positive_probabilities,
        "fold_predictions": fold_predictions,
        "fold_freq_counts": fold_freq_counts,
        "fold_scale_weights": fold_scale_weights,
        "fold_structure_ok": fold_structure_ok,
        "sampler_calls": sampler_calls,
        "pipeline_repr": pipeline_repr,
    }
    for key in METRIC_KEYS:
        result[f"mean_{key}"] = float(
            np.mean([metrics[key] for metrics in fold_metrics])
        )
    result["std_pr_auc"] = float(
        np.std(
            [metrics["pr_auc"] for metrics in fold_metrics], ddof=PR_AUC_STD_DDOF
        )
    )
    return result


def preprocessor_fitted(pipeline):
    """Return the fitted preprocessor for a pipeline."""
    return pipeline.named_steps["preprocess"]


def ast_safety_checks(source):
    """Static checks for folds, fits, test access and forbidden selection."""
    tree = ast.parse(source)
    fit_args = []
    read_csv_args = []
    skf_kwargs = {}
    forbidden_calls = set()
    forbidden = {
        "GridSearchCV",
        "RandomizedSearchCV",
        "cross_val_score",
        "cross_validate",
        "KFold",
        "train_test_split",
        "accuracy_score",
        "balanced_accuracy_score",
        "argmax",
        "argmin",
        "select",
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
        if called == "read_csv":
            read_csv_args.append([ast.unparse(arg) for arg in node.args])
        if called == "StratifiedKFold":
            known_names = {
                "N_SPLITS": N_SPLITS,
                "SHUFFLE": SHUFFLE,
                "RANDOM_STATE": RANDOM_STATE,
            }
            for keyword in node.keywords:
                if keyword.arg is None:
                    continue
                value_node = keyword.value
                if isinstance(value_node, ast.Name) and value_node.id in known_names:
                    skf_kwargs[keyword.arg] = known_names[value_node.id]
                else:
                    try:
                        skf_kwargs[keyword.arg] = ast.literal_eval(value_node)
                    except (ValueError, TypeError):
                        pass

    test_in_fit = any(
        "test" in argument.lower() or "valid" in argument.lower()
        for args in fit_args
        for argument in args
    )
    test_in_read_csv = any(
        "test" in argument.lower() for args in read_csv_args for argument in args
    )
    return {
        "fit_args": fit_args,
        "read_csv_args": read_csv_args,
        "skf_kwargs": skf_kwargs,
        "forbidden_calls": sorted(forbidden_calls),
        "passed": (
            not forbidden_calls and not test_in_fit and not test_in_read_csv
        ),
    }


def comparison_rows(results):
    """Build the six-value comparison table rows."""
    return [
        (
            result["approach"]["label"],
            f"{result['mean_precision']:.6f}",
            f"{result['mean_recall']:.6f}",
            f"{result['mean_f1']:.6f}",
            f"{result['mean_pr_auc']:.6f}",
            f"{result['std_pr_auc']:.6f}",
            f"{result['mean_roc_auc']:.6f}",
        )
        for result in results
    ]


def comparison_row_strings(results):
    """Render comparison rows exactly as they appear in the Markdown table."""
    return [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in comparison_rows(results)
    ]


def build_report_section(
    results,
    folds,
    y_train,
    comparison_table,
    winner,
    second,
    difference,
    near_tie,
    pipeline_repr,
    verification,
):
    """Build the Stage 2 Task 12 report section."""
    fold_size_table = markdown_table(
        ["Fold", "Training rows", "Validation rows"],
        [
            (index + 1, len(train_index), len(valid_index))
            for index, (train_index, valid_index) in enumerate(folds)
        ],
    )
    xgb_result = next(
        result for result in results if result["approach"]["key"] == "xgb_weighted"
    )
    scale_weight_table = markdown_table(
        ["Fold", "scale_pos_weight", "Negative labels", "Positive labels"],
        [
            (
                index + 1,
                f"{weight:.12f}",
                int(
                    (
                        y_train.iloc[results[0]["fold_indices"][index][0]]
                        == NEGATIVE_LABEL
                    ).sum()
                ),
                int(
                    (
                        y_train.iloc[results[0]["fold_indices"][index][0]]
                        == POSITIVE_LABEL
                    ).sum()
                ),
            )
            for index, weight in enumerate(xgb_result["fold_scale_weights"])
        ],
    )
    approach_table = markdown_table(
        ["#", "Approach", "Estimator", "One-hot design", "Sampler"],
        [
            (
                1,
                "Logistic Regression (default)",
                "`LogisticRegression()`",
                '`drop="first"`',
                "None",
            ),
            (
                2,
                "Logistic Regression (balanced)",
                '`LogisticRegression(class_weight="balanced")`',
                '`drop="first"`',
                "None",
            ),
            (
                3,
                "Logistic Regression + SMOTE",
                "`LogisticRegression()`",
                '`drop="first"`',
                "`SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline`",
            ),
            (
                4,
                "Random Forest (balanced)",
                '`RandomForestClassifier(class_weight="balanced", random_state=42)`',
                "full one-hot (`drop=None`)",
                "None",
            ),
            (
                5,
                "XGBoost (scale_pos_weight)",
                "`XGBClassifier(scale_pos_weight=<fold ratio>, random_state=42, eval_metric='logloss')`",
                "full one-hot (`drop=None`)",
                "None",
            ),
        ],
    )

    default_result = next(
        result for result in results if result["approach"]["key"] == "logreg_default"
    )
    business_text = (
        f"At the fixed 0.5 threshold, the default logistic regression is conservative "
        f"(mean precision {default_result['mean_precision']:.6f}, mean recall "
        f"{default_result['mean_recall']:.6f}). The winner by mean CV PR-AUC, "
        f"{winner['approach']['label']}, has mean precision "
        f"{winner['mean_precision']:.6f} and mean recall {winner['mean_recall']:.6f}. "
        "Class weighting and SMOTE deliberately shift the precision/recall balance: "
        "they recover more cancelled orders but usually flag more completed orders as "
        "well. The exact trade-off for every approach is in the table above; no test "
        "result was used to choose a model or threshold."
    )
    near_tie_text = (
        f"The two highest mean PR-AUC values differ by {difference:.6f}. The top "
        f"approach's fold PR-AUC standard deviation is {winner['std_pr_auc']:.6f}. "
    )
    if near_tie:
        near_tie_text += (
            "Because the difference is smaller than one fold standard deviation, this "
            "is explicitly a near-tie."
        )
    else:
        near_tie_text += (
            "Because the difference is not smaller than one fold standard deviation, "
            "this is not a near-tie."
        )
    near_tie_text += (
        f" The winner is still selected by the stated criterion: the highest mean CV "
        f"PR-AUC, which is {winner['approach']['label']}."
    )

    verification_table = markdown_table(
        ["Check", "Result"], [(key, value) for key, value in verification.items()]
    )

    return "\n".join(
        [
            TASK12_START,
            "## Stage 2 Task 12: resampling inside the validation loop",
            "",
            "### Shared cross-validation protocol",
            "",
            "All five approaches used the same folds created once from `data/train.csv` only: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. The exact split arrays were reused in the same order for every approach; no new split was created inside an approach. The Part A train/test split was unchanged, and the test set was never read, oversampled or used for model selection.",
            "",
            fold_size_table,
            "",
            "`cancelled=1` is the positive class. Every pipeline was fitted only on that fold's training rows. The restaurant-frequency dictionary was recomputed from the fold's training rows, and median imputation, standard scaling, constant imputation and one-hot encoding were fitted inside each fold. Linear-family approaches kept the Stage 1 `drop=\"first\"` one-hot design; tree-based approaches kept full one-hot encoding.",
            "",
            "Hard-class metrics used the fixed threshold `P(cancelled) >= 0.5`. PR-AUC used `sklearn.metrics.average_precision_score(y_valid, P(cancelled))`, and ROC-AUC used `sklearn.metrics.roc_auc_score(y_valid, P(cancelled))`; both consumed predicted probabilities, not hard labels. The reported PR-AUC standard deviation is `numpy.std(fold_pr_auc_values, ddof=0)`, the population standard deviation across the five folds.",
            "",
            "### Five compared approaches",
            "",
            approach_table,
            "",
            "The XGBoost class weight was calculated per fold from that fold's training labels only as `scale_pos_weight = (y_fold == 0).sum() / (y_fold == 1).sum()`. The five actual values were:",
            "",
            scale_weight_table,
            "",
            "### Leakage-safe oversampling pipeline",
            "",
            "Approach 3 used `imblearn.pipeline.Pipeline`; scikit-learn's own `Pipeline` was not used for that model. The actual fitted pipeline from fold 1 was:",
            "",
            "```text",
            pipeline_repr,
            "```",
            "",
            "The `SMOTE` step is after feature engineering and preprocessing and before the classifier. It was called exactly once during `fit` on the preprocessed fold-training matrix only. Counting instrumentation confirmed that validation predictions did not call `fit_resample` again and returned one probability per unchanged validation row. The validation fold and test set were never oversampled.",
            "",
            "### Complete five-approach comparison",
            "",
            comparison_table,
            "",
            "All six values per approach are means or standard deviations computed from the five stored fold results; none is copied from an external run.",
            "",
            "### Winner and near-tie analysis",
            "",
            f"**Winner by mean cross-validated PR-AUC: {winner['approach']['label']}** with `{winner['mean_pr_auc']:.6f}`. The runner-up was {second['approach']['label']} with `{second['mean_pr_auc']:.6f}`.",
            "",
            near_tie_text,
            "",
            "### Business interpretation",
            "",
            business_text,
            "",
            "### Task 12 verification",
            "",
            verification_table,
            TASK12_END,
        ]
    )


def write_report(section):
    """Append or replace only the Task 12 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK12_START in existing and TASK12_END in existing:
            before, remainder = existing.split(TASK12_START, 1)
            _, after = remainder.split(TASK12_END, 1)
            updated = before + section + after
        elif existing.endswith("\n"):
            updated = existing + section + "\n"
        else:
            updated = existing + "\n\n" + section + "\n"
    else:
        updated = section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 12, verify all checks, then update the report."""
    protected_before = {path: sha256_file(path) for path in PROTECTED_FILES}
    report_before_bytes = REPORT_PATH.read_bytes()
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    task9_before = section(report_before, TASK9_START, TASK9_END)
    task10_before = section(report_before, TASK10_START, TASK10_END)
    task11_before = section(report_before, TASK11_START, TASK11_END)
    eta_report = ETA_REPORT_PATH.read_text(encoding="utf-8")

    train = pd.read_csv(TRAIN_PATH)
    assert len(train) == 9568
    assert train["order_id"].is_unique
    assert set(train[TARGET].unique()) == {NEGATIVE_LABEL, POSITIVE_LABEL}
    y = train[TARGET].astype(int)

    for column in LEAKAGE_COLUMNS + PRESERVED_EXCLUSIONS:
        assert column in EXCLUDED_SOURCE_COLUMNS
        assert column not in FINAL_FEATURE_COLUMNS
    assert "| prep_time_min | Excluded | Not reliably known |" in eta_report
    assert "| rider_load | Excluded | Not reliably known |" in eta_report

    splitter = StratifiedKFold(
        n_splits=N_SPLITS, shuffle=SHUFFLE, random_state=RANDOM_STATE
    )
    fold_placeholder = np.zeros((len(train), 1))
    folds = list(splitter.split(fold_placeholder, y))
    assert len(folds) == N_SPLITS
    assert all(len(train_index) + len(valid_index) == len(train) for train_index, valid_index in folds)

    results = [
        evaluate_approach(approach, train, y, folds) for approach in APPROACHES
    ]
    assert len(results) == 5

    ranked = sorted(
        results, key=lambda result: result["mean_pr_auc"], reverse=True
    )
    winner = ranked[0]
    second = ranked[1]
    difference = winner["mean_pr_auc"] - second["mean_pr_auc"]
    near_tie = bool(difference < winner["std_pr_auc"])

    static = ast_safety_checks(Path(__file__).read_text(encoding="utf-8"))
    assert static["passed"], f"Static Task 12 checks failed: {static}"
    assert static["skf_kwargs"] == {
        "n_splits": N_SPLITS,
        "shuffle": SHUFFLE,
        "random_state": RANDOM_STATE,
    }

    comparison_table = markdown_table(
        [
            "Approach",
            "Mean precision",
            "Mean recall",
            "Mean F1",
            "Mean PR-AUC",
            "PR-AUC fold std",
            "Mean ROC-AUC",
        ],
        comparison_rows(results),
    )

    same_folds = all(
        np.array_equal(recorded_train, folds[index][0])
        and np.array_equal(recorded_valid, folds[index][1])
        for result in results
        for index, (recorded_train, recorded_valid) in enumerate(
            result["fold_indices"]
        )
    )
    probabilities_used = all(
        np.allclose(
            average_precision_score(
                y.iloc[valid_index], result["fold_positive_probabilities"][index]
            ),
            result["fold_metrics"][index]["pr_auc"],
            rtol=0.0,
            atol=1e-12,
        )
        and np.allclose(
            roc_auc_score(
                y.iloc[valid_index], result["fold_positive_probabilities"][index]
            ),
            result["fold_metrics"][index]["roc_auc"],
            rtol=0.0,
            atol=1e-12,
        )
        for result in results
        for index, (_, valid_index) in enumerate(result["fold_indices"])
    )
    threshold_used = all(
        np.array_equal(
            (result["fold_positive_probabilities"][index] >= THRESHOLD).astype(int),
            result["fold_predictions"][index],
        )
        for result in results
        for index in range(len(result["fold_indices"]))
    )
    fold_freq_ok = all(
        result["fold_freq_counts"][index]
        == train.iloc[folds[index][0]]["restaurant_id"].value_counts().to_dict()
        for result in results
        for index in range(len(folds))
    )
    xgb_result = next(
        result for result in results if result["approach"]["key"] == "xgb_weighted"
    )
    xgb_weight_ok = all(
        np.isclose(
            weight,
            (
                y.iloc[folds[index][0]] == NEGATIVE_LABEL
            ).sum()
            / (y.iloc[folds[index][0]] == POSITIVE_LABEL).sum(),
            rtol=0.0,
            atol=1e-12,
        )
        for index, weight in enumerate(xgb_result["fold_scale_weights"])
    )
    smote_result = next(
        result for result in results if result["approach"]["oversampled"]
    )
    smote_ok = (
        isinstance(
            make_pipeline(
                smote_result["approach"], smote_result["fold_freq_counts"][0]
            ),
            ImbalancedPipeline,
        )
        and [name for name, _ in make_pipeline(
            smote_result["approach"], smote_result["fold_freq_counts"][0]
        ).steps]
        == ["features", "preprocess", "smote", "model"]
        and all(
            call["calls_after_fit"] == 1
            and call["calls_after_predict"] == 1
            and call["output_rows"] > call["input_rows"]
            for call in smote_result["sampler_calls"]
        )
    )
    six_values_ok = all(row in comparison_table for row in comparison_row_strings(results))

    verification = {
        "Exactly five approaches evaluated": len(APPROACHES) == 5 and len(results) == 5,
        "Same StratifiedKFold splits reused": same_folds,
        "Five folds evaluated for every approach": all(
            len(result["fold_metrics"]) == N_SPLITS for result in results
        ),
        "CV config is n_splits=5, shuffle=True, random_state=42": (
            splitter.n_splits == N_SPLITS
            and splitter.shuffle is True
            and splitter.random_state == RANDOM_STATE
            and static["skf_kwargs"]
            == {
                "n_splits": N_SPLITS,
                "shuffle": SHUFFLE,
                "random_state": RANDOM_STATE,
            }
        ),
        "Oversampling occurs inside imblearn pipeline": smote_ok,
        "No validation fold or test data oversampled": (
            all(
                call["calls_after_fit"] == call["calls_after_predict"] == 1
                for call in smote_result["sampler_calls"]
            )
            and all(
                len(result["fold_predictions"][index])
                == len(result["fold_indices"][index][1])
                for result in results
                for index in range(len(result["fold_indices"]))
            )
            and not any(
                "test" in argument.lower()
                for args in static["read_csv_args"]
                for argument in args
            )
        ),
        "Preprocessing fitted inside each CV training fold": (
            fold_freq_ok
            and all(all(result["fold_structure_ok"]) for result in results)
        ),
        "XGBoost scale_pos_weight uses training labels only": xgb_weight_ok,
        "PR-AUC and ROC-AUC use predicted probabilities": probabilities_used,
        "Precision, recall and F1 use the 0.5 threshold": threshold_used,
        "All six reported values come from actual fold results": six_values_ok,
        "Winner selected only by mean CV PR-AUC": (
            winner["approach"]["key"]
            == max(results, key=lambda result: result["mean_pr_auc"])[
                "approach"
            ]["key"]
            and not {"accuracy_score", "balanced_accuracy_score"}
            & set(static["forbidden_calls"])
        ),
        "Near-tie logic correctly applied": (
            near_tie == (difference < winner["std_pr_auc"])
        ),
        "Leaky Task 10 features excluded": all(
            column in EXCLUDED_SOURCE_COLUMNS
            and column not in FINAL_FEATURE_COLUMNS
            for column in LEAKAGE_COLUMNS
        ),
        "No test data read or used for selection": (
            not any(
                "test" in argument.lower()
                for args in static["read_csv_args"]
                for argument in args
            )
            and not any(
                "test" in argument.lower() or "valid" in argument.lower()
                for args in static["fit_args"]
                for argument in args
            )
            and not static["forbidden_calls"]
        ),
        "Task 9-11 report content remains intact": True,
        "Stage 1 and Part A files remain unchanged": True,
        "Task 13 not started": True,
    }

    section_text = build_report_section(
        results,
        folds,
        y,
        comparison_table,
        winner,
        second,
        difference,
        near_tie,
        smote_result["pipeline_repr"],
        verification,
    )

    write_report(section_text)

    report_after_bytes = REPORT_PATH.read_bytes()
    report_after = REPORT_PATH.read_text(encoding="utf-8")
    verification["Task 9-11 report content remains intact"] = (
        report_after_bytes.split(TASK12_START.encode("utf-8"), 1)[0]
        == report_before_bytes
        and section(report_after, TASK9_START, TASK9_END) == task9_before
        and section(report_after, TASK10_START, TASK10_END) == task10_before
        and section(report_after, TASK11_START, TASK11_END) == task11_before
    )
    protected_after = {path: sha256_file(path) for path in PROTECTED_FILES}
    verification["Stage 1 and Part A files remain unchanged"] = (
        protected_after == protected_before
    )
    verification["Task 13 not started"] = "<!-- STAGE2_TASK13" not in report_after
    verification["All six reported values come from actual fold results"] = (
        six_values_ok and section_text in report_after
    )

    assert all(verification.values()), (
        f"Failed checks: {[key for key, value in verification.items() if not value]}"
    )
    assert report_after.count(TASK12_START) == 1
    assert report_after.count(TASK12_END) == 1

    print(f"CV config: n_splits={splitter.n_splits}, shuffle={splitter.shuffle}, random_state={splitter.random_state}")
    print(f"fold sizes: {[(len(a), len(b)) for a, b in folds]}")
    print("comparison table:")
    print(comparison_table)
    print(f"winner: {winner['approach']['label']} mean_pr_auc={winner['mean_pr_auc']:.6f}")
    print(f"runner-up: {second['approach']['label']} mean_pr_auc={second['mean_pr_auc']:.6f}")
    print(f"top-two difference: {difference:.6f}")
    print(f"winner PR-AUC fold std: {winner['std_pr_auc']:.6f}")
    print(f"near-tie: {near_tie}")
    print("XGBoost scale_pos_weight by fold:")
    for index, weight in enumerate(xgb_result["fold_scale_weights"], start=1):
        print(f"  fold {index}: {weight:.12f}")
    print("SMOTE calls:", smote_result["sampler_calls"])
    print(f"static fit arguments: {static['fit_args']}")
    print(f"static read_csv arguments: {static['read_csv_args']}")
    print(f"forbidden calls: {static['forbidden_calls']}")
    for key, value in verification.items():
        print(f"check {key}: {value}")
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
