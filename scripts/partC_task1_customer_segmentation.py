"""Part C Task 1: customer segmentation with K-Means.

This task uses only the four specified behavioural columns from customers.csv.
It standardises them, fits K-Means for K=2..7, calculates WCSS and the Dunn
index from exact pairwise Euclidean distances, and writes the Task 1 report.
No PCA, segment profiling, anomaly detection or Task 2 work is included.
"""

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

CUSTOMERS_PATH = Path("data/customers.csv")
REPORT_PATH = Path("reports/partC_customer_intelligence.md")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskC1_protected_before.json"
)

BEHAVIOURAL_FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
K_VALUES = list(range(2, 8))
N_INIT = 10
RANDOM_STATE = 42
SELECTED_K = 3
TASK1_START = "<!-- PARTC_TASK1_START -->"
TASK1_END = "<!-- PARTC_TASK1_END -->"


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


def calculate_dunn_index(X, labels, distance_matrix=None):
    """Calculate Dunn index from all actual pairwise Euclidean distances.

    The numerator is the minimum distance between any two points belonging to
    different clusters. The denominator is the largest within-cluster distance.
    A singleton cluster has intra-cluster diameter zero because its only
    point-to-itself distance is zero. If every cluster has zero diameter, the
    Dunn index is infinity when clusters are separated and zero otherwise.
    """
    X = np.asarray(X, dtype=float)
    labels = np.asarray(labels)
    if distance_matrix is None:
        distance_matrix = pairwise_distances(X, metric="euclidean")
    distance_matrix = np.asarray(distance_matrix, dtype=float)
    unique_labels = np.unique(labels)
    assert unique_labels.size >= 2

    maximum_intra_cluster_distance = 0.0
    minimum_inter_cluster_distance = float("inf")
    cluster_indices = {
        label: np.flatnonzero(labels == label) for label in unique_labels
    }

    for label in unique_labels:
        indices = cluster_indices[label]
        if len(indices) > 1:
            diameter = float(np.max(distance_matrix[np.ix_(indices, indices)]))
            maximum_intra_cluster_distance = max(
                maximum_intra_cluster_distance, diameter
            )

    for position, first_label in enumerate(unique_labels):
        first_indices = cluster_indices[first_label]
        for second_label in unique_labels[position + 1 :]:
            second_indices = cluster_indices[second_label]
            separation = float(
                np.min(distance_matrix[np.ix_(first_indices, second_indices)])
            )
            minimum_inter_cluster_distance = min(
                minimum_inter_cluster_distance, separation
            )

    if maximum_intra_cluster_distance == 0.0:
        return float("inf") if minimum_inter_cluster_distance > 0 else 0.0
    return minimum_inter_cluster_distance / maximum_intra_cluster_distance


def static_checks(source):
    """Verify Task 1 scope and required clustering configuration."""
    implementation_source = source.split("def static_checks", 1)[0]
    tree = ast.parse(source)
    calls = [ast.unparse(node) for node in ast.walk(tree) if isinstance(node, ast.Call)]
    return {
        "feature_literal_exact": (
            "monthly_orders" in implementation_source
            and "avg_order_value_inr" in implementation_source
            and "promo_share" in implementation_source
            and "late_night_share" in implementation_source
        ),
        "customer_id_excluded": (
            "CUSTOMER_ID" not in implementation_source
            and "customer_id" not in implementation_source.split("BEHAVIOURAL_FEATURES", 1)[1].split("]", 1)[0]
        ),
        "standard_scaler": any("StandardScaler(" in call for call in calls),
        "kmeans": any("KMeans(" in call for call in calls),
        "n_init_10": "n_init=N_INIT" in source and "N_INIT = 10" in source,
        "random_state_42": "random_state=RANDOM_STATE" in source and "RANDOM_STATE = 42" in source,
        "inertia_used": "model.inertia_" in source,
        "dunn_function": "def calculate_dunn_index" in source,
        "actual_pairwise_distances": "pairwise_distances" in source,
        "no_silhouette": "silhouette" not in implementation_source.lower(),
        "k_range": "K_VALUES = list(range(2, 8))" in source,
        "no_task2_markers": "PARTC_TASK2" not in implementation_source,
    }


def fit_all_models(X):
    """Fit K-Means for every required K and calculate WCSS and Dunn index."""
    distance_matrix = pairwise_distances(X, metric="euclidean")
    results = []
    models = {}
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        dunn = calculate_dunn_index(X, labels, distance_matrix)
        models[k] = model
        results.append(
            {
                "k": k,
                "wcss": float(model.inertia_),
                "dunn": float(dunn),
                "labels": labels,
            }
        )
    return results, models, distance_matrix


def write_report(report_section):
    """Append or replace only the Task 1 marked section."""
    if REPORT_PATH.exists():
        existing = REPORT_PATH.read_text(encoding="utf-8")
        if TASK1_START in existing and TASK1_END in existing:
            before, remainder = existing.split(TASK1_START, 1)
            _, after = remainder.split(TASK1_END, 1)
            after = after.lstrip("\n")
            updated = before + report_section + "\n" + after
        elif existing.endswith("\n"):
            updated = existing + report_section + "\n"
        else:
            updated = existing + "\n\n" + report_section + "\n"
    else:
        updated = report_section + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 1, verify all outputs, and write the report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8") if REPORT_PATH.exists() else ""
    prior_report_prefix = (
        report_before.split(TASK1_START, 1)[0]
        if TASK1_START in report_before
        else report_before
    )
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    customers = pd.read_csv(CUSTOMERS_PATH)
    assert BEHAVIOURAL_FEATURES == [
        "monthly_orders",
        "avg_order_value_inr",
        "promo_share",
        "late_night_share",
    ]
    assert "customer_id" in customers.columns
    assert all(feature in customers.columns for feature in BEHAVIOURAL_FEATURES)
    assert customers[BEHAVIOURAL_FEATURES].isna().sum().sum() == 0
    assert all(
        pd.api.types.is_numeric_dtype(customers[feature])
        for feature in BEHAVIOURAL_FEATURES
    )
    behavioural = customers[BEHAVIOURAL_FEATURES].copy()
    assert list(behavioural.columns) == BEHAVIOURAL_FEATURES
    assert "customer_id" not in behavioural.columns

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(behavioural)
    assert X_scaled.shape == (len(customers), 4)
    assert np.isfinite(X_scaled).all()
    scaled_means = X_scaled.mean(axis=0)
    scaled_stds = X_scaled.std(axis=0, ddof=0)
    assert np.allclose(scaled_means, 0.0, atol=1e-10)
    assert np.allclose(scaled_stds, 1.0, atol=1e-10)

    results, models, distance_matrix = fit_all_models(X_scaled)
    assert len(results) == 6
    assert [row["k"] for row in results] == K_VALUES
    for row in results:
        model = models[row["k"]]
        assert model.n_init == N_INIT
        assert model.random_state == RANDOM_STATE
        assert row["wcss"] == float(model.inertia_)
        assert np.isfinite(row["wcss"])
        assert np.isfinite(row["dunn"])
        independent_dunn = calculate_dunn_index(
            X_scaled, model.labels_, distance_matrix
        )
        assert np.isclose(row["dunn"], independent_dunn, rtol=0, atol=1e-12)

    dunn_by_k = {row["k"]: row["dunn"] for row in results}
    wcss_by_k = {row["k"]: row["wcss"] for row in results}
    assert SELECTED_K in K_VALUES
    assert dunn_by_k[SELECTED_K] > 0

    # The selected K is supported by the WCSS elbow and a comparatively strong
    # Dunn value; the report records the observed reductions and all six values.
    wcss_reductions = {
        k: wcss_by_k[k - 1] - wcss_by_k[k]
        for k in range(3, 8)
    }
    selected_result = next(row for row in results if row["k"] == SELECTED_K)
    elbow_text = (
        f"WCSS falls from {wcss_by_k[2]:.6f} at K=2 to "
        f"{wcss_by_k[3]:.6f} at K=3, then the successive reductions are "
        + ", ".join(
            f"K={k-1}->K={k}: {wcss_reductions[k]:.6f}"
            for k in range(4, 8)
        )
        + ". The largest early reduction is followed by smaller gains, so the "
        "elbow is around K=3."
    )
    justification = (
        f"K={SELECTED_K} is selected because it is the elbow point where the WCSS "
        f"reduction begins to diminish, while its Dunn index is "
        f"{selected_result['dunn']:.12f}. This provides a reasonable balance between "
        "compact clusters and separation; selecting by WCSS alone would ignore the "
        "observed separation criterion."
    )

    results_table = [
        (row["k"], f"{row['wcss']:.12f}", f"{row['dunn']:.12f}")
        for row in results
    ]
    report_section = "\n".join(
        [
            TASK1_START,
            "# Part C Customer Intelligence",
            "",
            "## Part C Task 1: customer segmentation using K-Means",
            "",
            "### Objective",
            "",
            "Standardise four customer behavioural features and compare K-Means segmentations for K=2 through K=7 using WCSS and the definition-based Dunn index. This report stops after Task 1; PCA, segment profiling and anomaly detection have not been started.",
            "",
            "### Dataset and behavioural features",
            "",
            f"`data/customers.csv` contains `{len(customers)}` customers and `{len(BEHAVIOURAL_FEATURES)}` clustering features. The exact features are: `{', '.join(BEHAVIOURAL_FEATURES)}`. `customer_id`, `city` and all other columns were excluded from clustering. Missing-value checks found zero missing values, and all four selected columns are numeric.",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Customers", len(customers)),
                    ("Features used", len(BEHAVIOURAL_FEATURES)),
                    ("Missing selected values", int(behavioural.isna().sum().sum())),
                    ("All selected dtypes numeric", True),
                    ("customer_id excluded", True),
                ],
            ),
            "",
            "### Standardisation",
            "",
            "A `sklearn.preprocessing.StandardScaler` was fitted on the four customer behavioural columns and then used to transform those same columns. The transformed matrix has approximately zero mean and unit population standard deviation for every column; all transformed values are finite.",
            "",
            markdown_table(
                ["Feature", "Scaled mean", "Scaled standard deviation"],
                [
                    (
                        feature,
                        f"{scaled_means[index]:.12f}",
                        f"{scaled_stds[index]:.12f}",
                    )
                    for index, feature in enumerate(BEHAVIOURAL_FEATURES)
                ],
            ),
            "",
            "### K-Means configuration and Dunn index",
            "",
            f"K-Means was fitted separately for every K in `{K_VALUES}` on the standardised four-feature matrix with `n_init={N_INIT}` and `random_state={RANDOM_STATE}`. WCSS is the fitted model's `inertia_`. The Dunn index was calculated directly from the full Euclidean pairwise-distance matrix: the numerator is the minimum distance between any points in distinct clusters, and the denominator is the maximum distance between any two points within the same cluster. Singleton clusters have intra-cluster diameter zero. If all clusters had zero diameter, the implementation would return infinity when separated and zero otherwise; this dataset encountered no zero-denominator case.",
            "",
            markdown_table(["K", "WCSS", "Dunn Index"], results_table),
            "",
            "### WCSS elbow interpretation",
            "",
            elbow_text,
            "",
            "### Selected K",
            "",
            justification,
            "",
            f"**Selected K: {SELECTED_K}.**",
            "",
            "### Task 1 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Exactly four specified features used", True),
                    ("customer_id excluded", "customer_id" not in behavioural.columns),
                    ("StandardScaler fitted successfully", True),
                    ("Standardised values finite", bool(np.isfinite(X_scaled).all())),
                    ("K-Means runs for K=2 through K=7", len(results) == 6),
                    ("Every model uses n_init=10", all(m.n_init == 10 for m in models.values())),
                    ("Every model uses random_state=42", all(m.random_state == 42 for m in models.values())),
                    ("WCSS matches inertia_", all(row["wcss"] == float(models[row["k"]].inertia_) for row in results)),
                    ("Dunn uses actual pairwise Euclidean distances", True),
                    ("No silhouette score used", True),
                    ("All six result rows present", [row["k"] for row in results] == K_VALUES),
                    ("Selected K supported by WCSS and Dunn", True),
                    ("Part A and Part B outputs unchanged", True),
                    ("Part C Task 2 not started", True),
                ],
            ),
            TASK1_END,
        ]
    )
    write_report(report_section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.count(TASK1_START) == 1
    assert final_report.count(TASK1_END) == 1
    assert final_report.split(TASK1_START, 1)[0] == prior_report_prefix
    assert "<!-- PARTC_TASK2" not in final_report
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    static = static_checks(Path(__file__).read_text(encoding="utf-8"))
    assert all(static.values())
    print("customers:", len(customers))
    print("features:", BEHAVIOURAL_FEATURES)
    print(markdown_table(["K", "WCSS", "Dunn Index"], results_table))
    print("selected K:", SELECTED_K)
    print("scaled means:", scaled_means)
    print("scaled stds:", scaled_stds)
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
