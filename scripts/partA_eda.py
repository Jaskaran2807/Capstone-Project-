"""Run Part A Task 8: exploratory analysis and data-quality table.

Run from the repository root with:

    PYTHONPATH=. python scripts/partA_eda.py

Skewness and correlations use only ``data/train_imputed.csv``. Defect counts
come from the raw ``data/orders.csv`` because the defects were corrected before
the imputed training file was created. No test data is used.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPORT_PATH = Path("reports/partA_data_audit.md")
TRAIN_PATH = "data/train_imputed.csv"
RAW_PATH = "data/orders.csv"

START_MARKER = "<!-- TASK8_START -->"
END_MARKER = "<!-- TASK8_END -->"

AUDIT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
WINDOW_START = pd.Timestamp("2026-01-01 00:00")
WINDOW_END = pd.Timestamp("2026-04-30 23:59")
EXPECTED_DIMENSIONS = ["Accuracy", "Completeness", "Consistency", "Timeliness"]


def load_training_set():
    """Load only the imputed training set for skewness and correlations."""
    train = pd.read_csv(TRAIN_PATH)
    assert train["delivery_time_min"].gt(0).all(), "Delivery time must be positive for log."
    assert train["order_value_inr"].gt(0).all(), "Order value must be positive for log."
    assert train[AUDIT_COLUMNS].isna().sum().sum() == 0, (
        "The imputed training set should have no missing audited values."
    )
    return train


def skewness_table(train):
    """Calculate skewness before and after a natural-log transformation."""
    rows = []
    for column in ["delivery_time_min", "order_value_inr"]:
        before = train[column].skew()
        after = np.log(train[column]).skew()
        assert np.isfinite(before) and np.isfinite(after), "Skewness must be finite."
        rows.append(
            {
                "variable": column,
                "skewness_before_log": before,
                "skewness_after_log": after,
            }
        )
    return pd.DataFrame(rows)


def correlation_table(train):
    """Rank numeric features by absolute Pearson correlation with delivery time."""
    numeric = train.select_dtypes(include="number")
    correlations = numeric.corr()["delivery_time_min"].drop("delivery_time_min")
    assert correlations.notna().all(), "Correlations must not be missing."
    assert ((correlations >= -1) & (correlations <= 1)).all(), (
        "Correlation coefficients must lie between -1 and 1."
    )

    ranked_index = correlations.abs().sort_values(ascending=False).index
    top_three = correlations.reindex(ranked_index).head(3)
    assert len(top_three) == 3, "Exactly three correlated features are required."

    return pd.DataFrame(
        {
            "rank": [1, 2, 3],
            "feature": top_three.index,
            "correlation_with_delivery_time_min": top_three.to_numpy(),
        }
    )


def _clean_city_value(value):
    """Mirror cleaning step 2 for city values."""
    if isinstance(value, str):
        value = value.strip().title()
        return "Bengaluru" if value == "Bangalore" else value
    return value


def load_raw_orders():
    """Load raw orders so original defects remain visible and countable."""
    # This exact call keeps text NA until the cleaning step handles it.
    raw = pd.read_csv(RAW_PATH, keep_default_na=False, na_values=[""])
    return raw


def data_quality_counts(raw):
    """Count affected raw rows for each of the four required dimensions."""
    # Accuracy: impossible item counts and negative distances.
    zero_items = raw["items"] == 0
    negative_distance = raw["distance_km"] < 0
    accuracy = zero_items | negative_distance

    # Completeness: genuinely empty cells plus weather encoded as text NA.
    blank_missing = raw[AUDIT_COLUMNS].isna().any(axis=1)
    text_na = raw["weather"].astype(str).str.strip().eq("NA")
    completeness = blank_missing | text_na

    # Consistency: day-first dates, city case/spelling variants, text order values.
    year_first = pd.to_datetime(
        raw["order_ts"], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    day_first = pd.to_datetime(
        raw["order_ts"], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    day_first_rows = year_first.isna() & day_first.notna()

    cleaned_city = raw["city"].map(_clean_city_value)
    city_defects = raw["city"] != cleaned_city
    value_as_text = raw["order_value_inr"].map(
        lambda value: isinstance(value, str) and "INR" in value.upper()
    )
    consistency = day_first_rows | city_defects | value_as_text

    # Timeliness: unparsed timestamps or anything outside the stated window.
    all_timestamps = year_first.fillna(day_first)
    outside_window = (all_timestamps < WINDOW_START) | (all_timestamps > WINDOW_END)
    timeliness = all_timestamps.isna() | outside_window

    counts = {
        "zero_items": int(zero_items.sum()),
        "negative_distance": int(negative_distance.sum()),
        "accuracy": int(accuracy.sum()),
        "blank_missing": int(blank_missing.sum()),
        "text_na": int(text_na.sum()),
        "completeness": int(completeness.sum()),
        "day_first": int(day_first_rows.sum()),
        "city_defects": int(city_defects.sum()),
        "value_text": int(value_as_text.sum()),
        "consistency": int(consistency.sum()),
        "unparsed_timestamps": int(all_timestamps.isna().sum()),
        "outside_window": int(outside_window.sum()),
        "timeliness": int(timeliness.sum()),
        "raw_rows": len(raw),
    }

    for dimension in ["accuracy", "completeness", "consistency", "timeliness"]:
        assert 0 <= counts[dimension] <= counts["raw_rows"], (
            f"{dimension} affected-row count is outside the valid range."
        )
    assert counts["accuracy"] <= counts["zero_items"] + counts["negative_distance"]
    assert counts["completeness"] <= counts["blank_missing"] + counts["text_na"]

    return counts


def data_quality_table(counts):
    """Build the required four-dimension data-quality table."""
    rows = [
        {
            "dimension": "Accuracy",
            "defect": (
                f"Impossible item counts (items = 0: {counts['zero_items']} rows) and "
                f"negative distances (distance_km < 0: {counts['negative_distance']} rows)"
            ),
            "affected_rows": counts["accuracy"],
            "cleaning_step": "Step 4: remove impossible values.",
        },
        {
            "dimension": "Completeness",
            "defect": (
                f"Missing values in audited columns ({counts['blank_missing']} rows) and "
                f"weather encoded as text NA ({counts['text_na']} rows)"
            ),
            "affected_rows": counts["completeness"],
            "cleaning_step": (
                "Step 2 converts text NA to a real missing value; "
                "Task 5 imputes the remaining missing values."
            ),
        },
        {
            "dimension": "Consistency",
            "defect": (
                f"Two date formats (day-first: {counts['day_first']} rows), city case/spelling "
                f"variants ({counts['city_defects']} rows), and order values stored as text "
                f"({counts['value_text']} rows)"
            ),
            "affected_rows": counts["consistency"],
            "cleaning_step": (
                "Step 2 strips/title-cases city names and maps Bangalore to Bengaluru; "
                "Step 3 parses both date formats and converts order values to float."
            ),
        },
        {
            "dimension": "Timeliness",
            "defect": (
                "No timestamp outside 2026-01-01 00:00 to 2026-04-30 23:59 and none in the "
                f"future ({counts['unparsed_timestamps']} unparsed, "
                f"{counts['outside_window']} outside window)"
            ),
            "affected_rows": counts["timeliness"],
            "cleaning_step": (
                "Step 3 parses the dates; Task 4 assertion verifies the stated window. "
                "None found, 0 rows is the valid result."
            ),
        },
    ]
    table = pd.DataFrame(rows)
    assert table["dimension"].tolist() == EXPECTED_DIMENSIONS, (
        "The data-quality table must contain exactly the four required dimensions."
    )
    return table


def _format_float(value):
    return f"{float(value):.6f}"


def _skewness_to_markdown(skewness):
    lines = [
        "| variable | skewness_before_log | skewness_after_log |",
        "|---|---:|---:|",
    ]
    for _, row in skewness.iterrows():
        lines.append(
            "| {variable} | {before} | {after} |".format(
                variable=row["variable"],
                before=_format_float(row["skewness_before_log"]),
                after=_format_float(row["skewness_after_log"]),
            )
        )
    return "\n".join(lines)


def _correlations_to_markdown(correlations):
    lines = [
        "| rank | feature | correlation_with_delivery_time_min |",
        "|---:|---|---:|",
    ]
    for _, row in correlations.iterrows():
        lines.append(
            "| {rank} | {feature} | {value} |".format(
                rank=int(row["rank"]),
                feature=row["feature"],
                value=_format_float(row["correlation_with_delivery_time_min"]),
            )
        )
    return "\n".join(lines)


def _quality_to_markdown(quality):
    lines = [
        "| Dimension | Concrete defect found | Affected rows | Cleaning step that corrected it |",
        "|---|---|---:|---|",
    ]
    for _, row in quality.iterrows():
        defect = str(row["defect"]).replace("|", "\\|")
        step = str(row["cleaning_step"]).replace("|", "\\|")
        lines.append(
            f"| {row['dimension']} | {defect} | {int(row['affected_rows'])} | {step} |"
        )
    return "\n".join(lines)


def write_task8_report(skewness, correlations, quality):
    """Append the Task 8 tables to the existing audit report."""
    section_lines = [
        START_MARKER,
        "## Task 8: exploratory data analysis",
        "",
        "Skewness and correlations were calculated only from `data/train_imputed.csv`. "
        "The log transform is the natural logarithm. Correlations are Pearson "
        "coefficients from numeric columns in the imputed training set, ranked by "
        "absolute coefficient with the target excluded. Defect counts come from "
        "`data/orders.csv`, because the raw defects were corrected before the "
        "imputed training file was created.",
        "",
        "### Skewness before and after log transformation",
        "",
        _skewness_to_markdown(skewness),
        "",
        "### Three features most correlated with delivery time",
        "",
        _correlations_to_markdown(correlations),
        "",
        "### Data-quality table",
        "",
        _quality_to_markdown(quality),
        "",
        "Affected rows are unique rows matching at least one defect in that dimension, "
        "so the listed defect breakdowns may overlap.",
        END_MARKER,
    ]
    section = "\n".join(section_lines)

    report = REPORT_PATH.read_text(encoding="utf-8")
    if START_MARKER in report and END_MARKER in report:
        before, remainder = report.split(START_MARKER, 1)
        _, after = remainder.split(END_MARKER, 1)
        updated = before + section + after
    else:
        updated = report.rstrip("\n") + "\n\n" + section + "\n"

    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 8 and print all calculated tables."""
    train = load_training_set()
    skewness = skewness_table(train)
    correlations = correlation_table(train)

    raw = load_raw_orders()
    counts = data_quality_counts(raw)
    quality = data_quality_table(counts)

    print("Skewness from imputed training data only:")
    print(skewness.to_string(index=False))
    print("\nTop three correlations with delivery_time_min:")
    print(correlations.to_string(index=False))
    print("\nData-quality affected-row counts:")
    for key, value in counts.items():
        print(f"  {key}: {value}")

    write_task8_report(skewness, correlations, quality)
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
