"""Reusable cleaning helpers for Part A of the capstone project.

The raw orders file must be loaded like this before calling ``clean_orders``:

    pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

That keeps the text ``NA`` in ``weather`` as a string until cleaning step 2,
where this module converts it to a real missing value.

Run scripts from the repository root so that ``reports/partA_data_audit.md``
is written in the expected place.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# The four columns whose missing cells are counted after every cleaning step.
MISSING_COUNT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]

# Values used by the Part A Task 4 assertion checks.
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
FIRST_ALLOWED_TS = pd.Timestamp("2026-01-01 00:00")
LAST_ALLOWED_TS = pd.Timestamp("2026-04-30 23:59")


def _count_missing_cells(df):
    """Return the total number of missing cells in the four audited columns."""
    return int(df[MISSING_COUNT_COLUMNS].isna().sum().sum())


def _strip_string_values(df):
    """Strip leading/trailing whitespace from string values without touching numbers."""
    cleaned = df.copy()
    for column in cleaned.columns:
        is_text_column = (
            pd.api.types.is_object_dtype(cleaned[column])
            or pd.api.types.is_string_dtype(cleaned[column])
        )
        if is_text_column:
            cleaned[column] = cleaned[column].map(
                lambda value: value.strip() if isinstance(value, str) else value
            )
    return cleaned


def _remove_inr_format(value):
    """Turn a value like 'INR 1,240' into the plain string '1240'."""
    if isinstance(value, str):
        return value.replace("INR", "").replace(",", "").strip()
    return value


def _write_audit_table(log_rows):
    """Write the cleaning-step counts to the Part A audit report."""
    report_path = Path("reports/partA_data_audit.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Part A Data Audit",
        "",
        "Cleaning-step log produced by `src.cleaning.clean_orders`.",
        "",
        "Missing cells are the total missing values across `distance_km`, "
        "`prep_time_min`, `rider_load` and `weather`.",
        "",
        "Later Part A steps append outlier and imputation rows to this table.",
        "",
        "| Stage | Row count | Missing cells |",
        "|---|---:|---:|",
    ]
    for stage, row_count, missing_cells in log_rows:
        lines.append(f"| {stage} | {row_count} | {missing_cells} |")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def append_audit_rows(rows):
    """Append extra result rows to the existing Part A audit table."""
    report_path = Path("reports/partA_data_audit.md")
    lines = report_path.read_text(encoding="utf-8").rstrip("\n").splitlines()
    for stage, row_count, missing_cells in rows:
        lines.append(f"| {stage} | {row_count} | {missing_cells} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def validate_cleaned_orders(df):
    """Run the Part A Task 4 assertions and print the cleaned row count.

    Plain ``assert`` statements are used so the check fails loudly if any
    cleaned-data rule is broken.
    """
    assert not df.duplicated().any(), "Duplicate rows remain after cleaning."

    actual_cities = set(df["city"].unique())
    assert actual_cities == EXPECTED_CITIES, (
        f"city must contain exactly {EXPECTED_CITIES}, found {actual_cities}"
    )

    assert (df["items"] >= 1).all(), "items must be at least 1."

    distance_present = df["distance_km"].notna()
    assert (df.loc[distance_present, "distance_km"] > 0).all(), (
        "distance_km must be positive wherever it is present."
    )

    assert df["order_ts"].notna().all(), "Some order_ts values were not parsed."
    timestamps_in_range = (df["order_ts"] >= FIRST_ALLOWED_TS) & (
        df["order_ts"] <= LAST_ALLOWED_TS
    )
    assert timestamps_in_range.all(), (
        "order_ts must be between 2026-01-01 00:00 and 2026-04-30 23:59 inclusive."
    )

    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), (
        "order_value_inr must be numeric."
    )

    print(f"cleaned row count: {len(df)}")


def clean_orders(df):
    """Clean the raw orders table and write the cleaning-step audit log.

    The four cleaning steps are applied in the exact order required by
    Part A Task 2. Remaining missing values are left in place, and extreme
    order values are kept unchanged apart from being converted to floats.
    The Task 4 assertion checks run automatically after step 4.

    Args:
        df: Raw orders DataFrame loaded with ``keep_default_na=False`` and
            ``na_values=[""]``.

    Returns:
        A new cleaned DataFrame.
    """
    log_rows = []

    # Log the starting point so the report shows where each change happens.
    log_rows.append(("Raw input", len(df), _count_missing_cells(df)))

    # Step 1: remove exact duplicate rows, keeping the first occurrence.
    cleaned = df.drop_duplicates(keep="first").copy()
    log_rows.append(
        (
            "After step 1: remove exact duplicates",
            len(cleaned),
            _count_missing_cells(cleaned),
        )
    )

    # Step 2: standardise strings.
    # Strip whitespace from every text value first. Then tidy the city names
    # and turn the text "NA" in weather into a real missing value.
    cleaned = _strip_string_values(cleaned)
    cleaned["city"] = cleaned["city"].map(
        lambda value: value.title() if isinstance(value, str) else value
    )
    cleaned["city"] = cleaned["city"].replace("Bangalore", "Bengaluru")
    cleaned["weather"] = cleaned["weather"].replace("NA", np.nan)
    log_rows.append(
        (
            "After step 2: standardise strings",
            len(cleaned),
            _count_missing_cells(cleaned),
        )
    )

    # Step 3: correct data types.
    # Order values arrive as strings such as "INR 1,240", so remove the unit
    # and comma before converting to float. Missing values stay missing.
    cleaned["order_value_inr"] = pd.to_numeric(
        cleaned["order_value_inr"].map(_remove_inr_format)
    ).astype(float)

    # Parse each date format explicitly. Using one combined call with
    # format="mixed" would swap some ambiguous day-first dates, so year-first
    # and day-first strings are parsed separately and then combined.
    year_first = pd.to_datetime(
        cleaned["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    day_first = pd.to_datetime(
        cleaned["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    cleaned["order_ts"] = year_first.fillna(day_first)

    log_rows.append(
        (
            "After step 3: correct data types",
            len(cleaned),
            _count_missing_cells(cleaned),
        )
    )

    # Step 4: remove impossible values.
    # Rows with zero items or negative distance cannot be real orders.
    # Other missing values are deliberately kept for later Part A steps.
    cleaned = cleaned[
        (cleaned["items"] != 0) & ~(cleaned["distance_km"] < 0)
    ].copy()
    log_rows.append(
        (
            "After step 4: remove impossible values",
            len(cleaned),
            _count_missing_cells(cleaned),
        )
    )

    # Task 4: run the assertions now that all four cleaning steps are done.
    validate_cleaned_orders(cleaned)

    # Write the audit table now that all four steps have been logged.
    _write_audit_table(log_rows)

    return cleaned


def flag_outliers(train, test):
    """Add ``is_value_outlier`` to both sets using training-set IQR fences.

    The fences come only from ``train`` and are then applied to both sets.
    Flagged rows are kept unchanged; they are never removed or capped.
    """
    train_flagged = train.copy()
    test_flagged = test.copy()

    q1 = train["order_value_inr"].quantile(0.25)
    q3 = train["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_flagged["is_value_outlier"] = (
        (train_flagged["order_value_inr"] < lower_fence)
        | (train_flagged["order_value_inr"] > upper_fence)
    ).astype(int)
    test_flagged["is_value_outlier"] = (
        (test_flagged["order_value_inr"] < lower_fence)
        | (test_flagged["order_value_inr"] > upper_fence)
    ).astype(int)

    train_count = int(train_flagged["is_value_outlier"].sum())
    test_count = int(test_flagged["is_value_outlier"].sum())
    print(
        f"is_value_outlier flags: train={train_count}, test={test_count}, "
        f"fences=({lower_fence:.2f}, {upper_fence:.2f})"
    )

    return train_flagged, test_flagged


def impute_train_test(train, test):
    """Fill missing values using statistics learned from the training set only.

    Numeric columns use training medians and ``weather`` uses the training
    mode. The test set never supplies an imputation value.
    """
    train_imputed = train.copy()
    test_imputed = test.copy()

    numeric_columns = train_imputed.select_dtypes(include="number").columns
    for column in numeric_columns:
        if train_imputed[column].isna().any() or test_imputed[column].isna().any():
            median_value = train_imputed[column].median()
            train_imputed[column] = train_imputed[column].fillna(median_value)
            test_imputed[column] = test_imputed[column].fillna(median_value)

    weather_mode = train_imputed["weather"].mode()[0]
    train_imputed["weather"] = train_imputed["weather"].fillna(weather_mode)
    test_imputed["weather"] = test_imputed["weather"].fillna(weather_mode)

    assert train_imputed.isna().sum().sum() == 0, "Training set still has missing values."
    assert test_imputed.isna().sum().sum() == 0, "Test set still has missing values."

    print(f"weather mode learned from train: {weather_mode}")
    print("missing values after imputation: train=0, test=0")

    return train_imputed, test_imputed
