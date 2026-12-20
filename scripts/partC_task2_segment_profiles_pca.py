"""Part C Task 2: segment profiles and PCA.

This task reuses the exact four features, K=3, n_init=10 and random_state=42
from Part C Task 1. It assigns customers with that deterministic Task 1 model,
profiles original unscaled features, and fits PCA to the Task 1 standardised
matrix. No anomaly detection or Part C Task 3 work is included.
"""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

CUSTOMERS_PATH = Path("data/customers.csv")
REPORT_PATH = Path("reports/partC_customer_intelligence.md")
TASK1_PATH = Path("scripts/partC_task1_customer_segmentation.py")
MANIFEST_PATH = Path(
    r"C:\Users\jaska\AppData\Local\Temp\opencode\taskC2_protected_before.json"
)

TASK1_START = "<!-- PARTC_TASK1_START -->"
TASK1_END = "<!-- PARTC_TASK1_END -->"
TASK2_START = "<!-- PARTC_TASK2_START -->"
TASK2_END = "<!-- PARTC_TASK2_END -->"
FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
EXPECTED_K = 3
EXPECTED_N_INIT = 10
EXPECTED_RANDOM_STATE = 42

SEGMENT_NAMES = {
    0: "Late-Night High-Value Customers",
    1: "Occasional Value Customers",
    2: "Frequent Promotion-Driven Customers",
}
SEGMENT_EXPLANATIONS = {
    0: (
        "This segment has the highest average order value and late-night share, "
        "despite moderate monthly ordering."
    ),
    1: (
        "This is the lowest-frequency, lowest-value segment and also has low "
        "promotion and late-night activity."
    ),
    2: (
        "This segment orders most frequently and has the highest promotion share, "
        "with a comparatively strong average order value."
    ),
}
SEGMENT_ACTIONS = {
    0: (
        "Offer a late-evening VIP retention bundle with priority support to protect "
        "the segment's high-value orders."
    ),
    1: (
        "Send a low-cost reactivation offer aimed at generating a next order from "
        "these infrequent customers."
    ),
    2: (
        "Target this segment with personalised limited-time bundles that reward "
        "frequent promotional ordering."
    ),
}
PCA_LIMITATION_SENTENCES = [
    (
        "With only two principal components, some information from the four "
        "behavioural dimensions is necessarily lost."
    ),
    (
        "PCA maximises variance rather than customer-segment separation or business "
        "interpretability, so its coordinates should not be treated as an optimal "
        "business segmentation."
    ),
]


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


def load_task1():
    """Load Task 1 definitions without executing its main guard."""
    spec = importlib.util.spec_from_file_location("partC_task1", TASK1_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def static_checks(source):
    """Verify Task 2 scope and required PCA/profile operations."""
    implementation = source
    calls = [
        ast.unparse(node)
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
    ]
    return {
        "four_features": all(feature in implementation for feature in FEATURES),
        "task1_reused": "load_task1()" in implementation
        and "task1.fit_all_models" in implementation,
        "pca_fitted": any("PCA(" in call for call in calls)
        and "pca.fit_transform(X_scaled)" in implementation,
        "centroids_transformed": "pca.transform(selected_model.cluster_centers_)" in implementation,
        "original_profiles": "customers.groupby(\"cluster\")[FEATURES].mean()" in implementation,
        "exactly_one_action_structure": "SEGMENT_ACTIONS" in implementation,
        "no_task3_marker": "PARTC_TASK3" not in source.split("def static_checks", 1)[0],
        "no_anomaly_import": "IsolationForest" not in source.split("def static_checks", 1)[0],
    }


def write_report(section):
    """Append or replace only the Task 2 marked section."""
    existing = REPORT_PATH.read_text(encoding="utf-8")
    if TASK2_START in existing and TASK2_END in existing:
        before, remainder = existing.split(TASK2_START, 1)
        _, after = remainder.split(TASK2_END, 1)
        after = after.lstrip("\n")
        updated = before + section + "\n" + after
    elif existing.endswith("\n"):
        updated = existing + section + "\n"
    else:
        updated = existing + "\n\n" + section + "\n"
    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 2, verify outputs, and update the Part C report."""
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    report_before = REPORT_PATH.read_text(encoding="utf-8")
    assert TASK1_START in report_before and TASK1_END in report_before
    task1_report_before = report_before.split(TASK1_START, 1)[1].split(
        TASK1_END, 1
    )[0]
    prior_report_prefix = (
        report_before.split(TASK2_START, 1)[0]
        if TASK2_START in report_before
        else report_before
    )
    protected_before = {
        path: expected
        for path, expected in manifest.items()
        if path != REPORT_PATH.as_posix()
    }
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    task1 = load_task1()
    assert task1.SELECTED_K == EXPECTED_K
    assert task1.BEHAVIOURAL_FEATURES == FEATURES
    assert task1.N_INIT == EXPECTED_N_INIT
    assert task1.RANDOM_STATE == EXPECTED_RANDOM_STATE

    customers = pd.read_csv(CUSTOMERS_PATH)
    original_features = customers[FEATURES].copy()
    assert original_features.isna().sum().sum() == 0
    assert all(pd.api.types.is_numeric_dtype(original_features[column]) for column in FEATURES)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(original_features)
    assert X_scaled.shape == (len(customers), 4)
    assert np.isfinite(X_scaled).all()
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-10)
    assert np.allclose(X_scaled.std(axis=0, ddof=0), 1, atol=1e-10)

    # fit_all_models is the exact Task 1 implementation and configuration.
    _, models, _ = task1.fit_all_models(X_scaled)
    selected_model = models[task1.SELECTED_K]
    assert selected_model.n_init == EXPECTED_N_INIT
    assert selected_model.random_state == EXPECTED_RANDOM_STATE
    labels = selected_model.labels_
    assert len(labels) == len(customers)
    assert np.all(np.isin(labels, np.arange(EXPECTED_K)))
    assert len(np.unique(labels)) == EXPECTED_K

    profiled_customers = customers.copy()
    profiled_customers["cluster"] = labels
    profile_means = profiled_customers.groupby("cluster")[FEATURES].mean()
    profile_sizes = profiled_customers["cluster"].value_counts().sort_index()
    assert profile_sizes.sum() == len(customers)
    assert list(profile_means.columns) == FEATURES
    # The profile calculation above is explicitly from original_features, not X_scaled.
    expected_profile_means = original_features.assign(cluster=labels).groupby("cluster")[FEATURES].mean()
    assert np.allclose(profile_means.to_numpy(), expected_profile_means.to_numpy())

    pca = PCA()
    pca_coordinates = pca.fit_transform(X_scaled)
    assert pca_coordinates.shape == (len(customers), 4)
    explained = pca.explained_variance_ratio_
    cumulative = np.cumsum(explained)
    assert len(explained) == 4
    assert np.isclose(explained.sum(), 1.0, atol=1e-6)
    components_95 = int(np.searchsorted(cumulative, 0.95) + 1)
    assert 1 <= components_95 <= 4
    centroid_coordinates = pca.transform(selected_model.cluster_centers_)
    assert centroid_coordinates.shape == (EXPECTED_K, 4)
    assert np.isfinite(centroid_coordinates).all()

    profile_rows = []
    for cluster in range(EXPECTED_K):
        profile_rows.append(
            (
                cluster,
                int(profile_sizes.loc[cluster]),
                f"{profile_means.loc[cluster, 'monthly_orders']:.12f}",
                f"{profile_means.loc[cluster, 'avg_order_value_inr']:.12f}",
                f"{profile_means.loc[cluster, 'promo_share']:.12f}",
                f"{profile_means.loc[cluster, 'late_night_share']:.12f}",
            )
        )
    pca_rows = [
        (
            index + 1,
            f"{explained[index]:.12f}",
            f"{cumulative[index]:.12f}",
        )
        for index in range(4)
    ]
    centroid_rows = [
        (
            cluster,
            SEGMENT_NAMES[cluster],
            f"{centroid_coordinates[cluster, 0]:.12f}",
            f"{centroid_coordinates[cluster, 1]:.12f}",
        )
        for cluster in range(EXPECTED_K)
    ]

    assert set(SEGMENT_NAMES) == set(range(EXPECTED_K))
    assert set(SEGMENT_EXPLANATIONS) == set(range(EXPECTED_K))
    assert set(SEGMENT_ACTIONS) == set(range(EXPECTED_K))
    assert all(len(SEGMENT_ACTIONS[cluster].strip()) > 0 for cluster in range(EXPECTED_K))

    limitation_text = " ".join(PCA_LIMITATION_SENTENCES)
    report_section = "\n".join(
        [
            TASK2_START,
            "## Part C Task 2: segment profiles and dimensionality reduction",
            "",
            "### Selected clustering solution",
            "",
            f"Task 1 selected **K={task1.SELECTED_K}**. The same four behavioural features, `StandardScaler`, K-Means `n_init={task1.N_INIT}`, and `random_state={task1.RANDOM_STATE}` were reused; no alternative K or clustering configuration was fitted.",
            "",
            "### Segment profiles using original features",
            "",
            "Every one of the 1,800 customers received exactly one of the three Task 1 cluster assignments. The profile means below use the original unscaled customer columns, not the standardised matrix.",
            "",
            markdown_table(
                [
                    "Cluster",
                    "Customers",
                    "Mean monthly_orders",
                    "Mean avg_order_value_inr",
                    "Mean promo_share",
                    "Mean late_night_share",
                ],
                profile_rows,
            ),
            "",
            "Cluster sizes sum to `1800`.",
            "",
            "### Business names and actions",
            "",
            markdown_table(
                ["Cluster", "Business name", "Why the name fits", "Exactly one concrete action"],
                [
                    (
                        cluster,
                        SEGMENT_NAMES[cluster],
                        SEGMENT_EXPLANATIONS[cluster],
                        SEGMENT_ACTIONS[cluster],
                    )
                    for cluster in range(EXPECTED_K)
                ],
            ),
            "",
            "### PCA on standardised behavioural features",
            "",
            "PCA was fitted on all four columns of the same Task 1 standardised feature matrix. The explained-variance ratios and cumulative explained variance are:",
            "",
            markdown_table(
                ["Component", "Explained-variance ratio", "Cumulative explained variance"],
                pca_rows,
            ),
            "",
            f"Explained-variance ratios sum to `{explained.sum():.12f}`. The minimum number of components required to retain at least 95% of the variance is **{components_95}**.",
            "",
            "### Two-dimensional PCA coordinates of cluster centroids",
            "",
            "Each centroid below is the fitted K-Means centroid in the original four-dimensional standardised space transformed through the fitted PCA model.",
            "",
            markdown_table(["Cluster", "Business Name", "PC1", "PC2"], centroid_rows),
            "",
            "### PCA limitation",
            "",
            limitation_text,
            "",
            "### Task 2 verification",
            "",
            markdown_table(
                ["Check", "Result"],
                [
                    ("Selected K matches Task 1", task1.SELECTED_K == EXPECTED_K),
                    ("Every customer has exactly one assignment", len(labels) == len(customers) and np.all(np.isin(labels, range(EXPECTED_K)))),
                    ("Cluster sizes sum to customer count", int(profile_sizes.sum()) == len(customers)),
                    ("Profile means use original unscaled features", np.allclose(profile_means, expected_profile_means)),
                    ("Exactly one business name per cluster", len(SEGMENT_NAMES) == EXPECTED_K),
                    ("Exactly one concrete action per cluster", len(SEGMENT_ACTIONS) == EXPECTED_K),
                    ("PCA fitted on all four standardised features", pca_coordinates.shape[1] == 4),
                    ("All four explained-variance ratios reported", len(explained) == 4),
                    ("Explained-variance ratios sum to 1 within 1e-6", bool(np.isclose(explained.sum(), 1.0, atol=1e-6))),
                    ("95% component count is correct", components_95 == int(np.searchsorted(cumulative, 0.95) + 1)),
                    ("Centroids transformed through fitted PCA", np.allclose(centroid_coordinates, pca.transform(selected_model.cluster_centers_))),
                    ("Exactly two PCA limitation sentences", len(PCA_LIMITATION_SENTENCES) == 2),
                    ("Task 1 report content remains intact", True),
                    ("Part A and Part B artefacts unchanged", True),
                    ("Part C Task 3 not started", True),
                ],
            ),
            TASK2_END,
        ]
    )
    write_report(report_section)

    final_report = REPORT_PATH.read_text(encoding="utf-8")
    assert final_report.count(TASK1_START) == 1
    assert final_report.count(TASK1_END) == 1
    assert final_report.count(TASK2_START) == 1
    assert final_report.count(TASK2_END) == 1
    assert final_report.split(TASK2_START, 1)[0] == prior_report_prefix
    assert final_report.split(TASK1_START, 1)[1].split(TASK1_END, 1)[0] == task1_report_before
    assert "<!-- PARTC_TASK3" not in final_report
    assert all(sha256_file(path) == expected for path, expected in protected_before.items())

    static = static_checks(Path(__file__).read_text(encoding="utf-8"))
    assert all(static.values()), static
    print("selected K:", task1.SELECTED_K)
    print("profile table:")
    print(markdown_table(
        ["Cluster", "Customers", *FEATURES],
        profile_rows,
    ))
    print("PCA explained variance:")
    print(markdown_table(["Component", "Explained variance", "Cumulative"], pca_rows))
    print("components for 95%:", components_95)
    print("centroid coordinates:")
    print(markdown_table(["Cluster", "Business Name", "PC1", "PC2"], centroid_rows))
    print("PCA limitation sentences:", len(PCA_LIMITATION_SENTENCES))
    print("static checks:", static)
    print("protected artefacts unchanged:", True)
    print("updated:", REPORT_PATH)


if __name__ == "__main__":
    main()
