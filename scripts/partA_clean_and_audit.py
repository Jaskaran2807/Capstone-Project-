"""Run Part A Task 5: stratified split, outlier flag and train-only imputation.

Run from the repository root with:

    PYTHONPATH=. python scripts/partA_clean_and_audit.py

The script never writes to the generated raw data files. It only creates the
four Part A split files in data/ and appends Task 5 rows to the audit report.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import (
    MISSING_COUNT_COLUMNS,
    append_audit_rows,
    clean_orders,
    flag_outliers,
    impute_train_test,
)


def stratified_split(df, target_column, test_size, seed):
    """Split 80/20 while keeping the target-class proportions similar.

    ``numpy.random.RandomState(42)`` makes the split reproducible. The split
    happens here, before any fences, medians, modes or other statistics are
    calculated.
    """
    rng = np.random.RandomState(seed)
    test_indices = []

    for label in sorted(df[target_column].unique()):
        class_indices = df.index[df[target_column] == label].to_numpy().copy()
        n_test = int(round(len(class_indices) * test_size))
        rng.shuffle(class_indices)
        test_indices.extend(class_indices[:n_test].tolist())

    test_index = pd.Index(test_indices)
    train_index = df.index.difference(test_index)

    train_indices = train_index.to_numpy().copy()
    test_indices_array = test_index.to_numpy().copy()
    rng.shuffle(train_indices)
    rng.shuffle(test_indices_array)

    train = df.loc[train_indices].copy()
    test = df.loc[test_indices_array].copy()
    return train, test


def missing_cell_count(df):
    """Count missing cells in the four columns audited by Part A."""
    return int(df[MISSING_COUNT_COLUMNS].isna().sum().sum())


def main():
    """Execute Task 5 and save the required files and report rows."""
    raw = pd.read_csv(
        "data/orders.csv", keep_default_na=False, na_values=[""]
    )

    # Task 2 to 4: clean, audit and assert. clean_orders prints the row count.
    cleaned = clean_orders(raw)

    # Task 5: split first. No statistics are learned before this point.
    train, test = stratified_split(cleaned, "cancelled", 0.20, 42)
    print(f"split rows: train={len(train)}, test={len(test)}")
    print(
        "cancelled rate: "
        f"train={train['cancelled'].mean():.4f}, test={test['cancelled'].mean():.4f}"
    )

    # 5a: outlier fences are computed from train only and applied to both sets.
    # Flagged rows are kept. train.csv and test.csv are saved after the flag.
    train_flagged, test_flagged = flag_outliers(train, test)
    train_flag_count = int(train_flagged["is_value_outlier"].sum())
    test_flag_count = int(test_flagged["is_value_outlier"].sum())

    train_flagged.to_csv("data/train.csv", index=False)
    test_flagged.to_csv("data/test.csv", index=False)
    print("saved data/train.csv and data/test.csv with is_value_outlier")

    missing_before_train = missing_cell_count(train_flagged)
    missing_before_test = missing_cell_count(test_flagged)
    print(
        "missing cells kept in split files: "
        f"train={missing_before_train}, test={missing_before_test}"
    )

    # 5b: medians and the weather mode come from train only, then fill both.
    train_imputed, test_imputed = impute_train_test(train_flagged, test_flagged)
    train_imputed.to_csv("data/train_imputed.csv", index=False)
    test_imputed.to_csv("data/test_imputed.csv", index=False)
    print("saved data/train_imputed.csv and data/test_imputed.csv")

    # Append the Task 5 results to the same audit table used for cleaning.
    append_audit_rows(
        [
            (
                f"After step 5a: train.csv (outlier flags: {train_flag_count})",
                len(train_flagged),
                missing_before_train,
            ),
            (
                f"After step 5a: test.csv (outlier flags: {test_flag_count})",
                len(test_flagged),
                missing_before_test,
            ),
            (
                "After step 5b: train_imputed.csv",
                len(train_imputed),
                missing_cell_count(train_imputed),
            ),
            (
                "After step 5b: test_imputed.csv",
                len(test_imputed),
                missing_cell_count(test_imputed),
            ),
        ]
    )
    print(f"appended Task 5 rows to {Path('reports/partA_data_audit.md')}")


if __name__ == "__main__":
    main()
