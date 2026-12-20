"""Run Part A Task 6: left joins and pandas groupby summary tables.

Run from the repository root with:

    PYTHONPATH=. python scripts/partA_merge_and_groupby.py

Only ``data/train_imputed.csv`` is used for the training data. The generated
restaurants and customers files are read but never modified. Test data is not
used in this task.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPORT_PATH = Path("reports/partA_data_audit.md")
BY_CITY_WEATHER_CSV = Path("reports/partA_delivery_by_city_weather.csv")
LATE_BY_CITY_CSV = Path("reports/partA_late_orders_by_city.csv")

START_MARKER = "<!-- TASK6_START -->"
END_MARKER = "<!-- TASK6_END -->"


def load_task6_data():
    """Load the imputed training set and the two lookup tables."""
    train = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")

    assert train["customer_id"].notna().all(), "Training customer_id has missing values."
    assert train["restaurant_id"].notna().all(), "Training restaurant_id has missing values."
    assert restaurants["restaurant_id"].is_unique, "restaurant_id must be unique."
    assert customers["customer_id"].is_unique, "customer_id must be unique."
    assert "city" in train.columns, "The training set must contain its own city column."

    return train, restaurants, customers


def merge_training_data(train, restaurants, customers):
    """Left join restaurants and customers while checking every join."""
    # Drop the customer city so the training city remains the single city column.
    customers_without_city = customers.drop(columns=["city"])

    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    )
    assert (merged["_merge_restaurant"] != "left_only").all(), (
        "Restaurant join contains left_only rows."
    )

    merged = merged.merge(
        customers_without_city,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )
    assert (merged["_merge_customer"] != "left_only").all(), (
        "Customer join contains left_only rows."
    )

    # The source city must survive; no renamed duplicate city column is wanted.
    assert list(merged.columns).count("city") == 1, "Expected exactly one city column."
    assert "city_cust" not in merged.columns, "Unexpected duplicate customer city column."
    assert len(merged) == len(train), "A left join unexpectedly changed the row count."

    return merged


def build_pandas_tables(merged):
    """Build the two Task 6 summary tables with pandas groupby and agg."""
    by_city_weather = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
    )

    late_by_city = (
        merged.assign(delivery_over_60=merged["delivery_time_min"] > 60)
        .groupby("city", as_index=False)
        .agg(
            orders_above_60=("delivery_over_60", "sum"),
            total_orders=("order_id", "count"),
            pct_delivery_time_above_60=(
                "delivery_over_60",
                lambda values: values.mean() * 100,
            ),
        )
    )

    assert len(by_city_weather) == len(merged["city"].unique()) * len(
        merged["weather"].unique()
    ), "Expected one row for every city and weather combination."
    assert len(late_by_city) == len(merged["city"].unique()), (
        "Expected one late-order row per city."
    )
    assert by_city_weather["order_count"].sum() == len(merged), (
        "City/weather order counts must add up to all merged rows."
    )
    assert late_by_city["total_orders"].sum() == len(merged), (
        "Per-city order counts must add up to all merged rows."
    )

    return by_city_weather, late_by_city


def _format_markdown_value(value):
    """Format one value for a Markdown table without adding a dependency."""
    if pd.isna(value):
        return ""
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.6f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def dataframe_to_markdown(df):
    """Turn a small DataFrame into a Markdown table string."""
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    for _, row in df.iterrows():
        values = [_format_markdown_value(row[column]) for column in df.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_task6_report(by_city_weather, late_by_city):
    """Add the actual Task 6 tables to the existing audit report."""
    BY_CITY_WEATHER_CSV.parent.mkdir(parents=True, exist_ok=True)

    section_lines = [
        START_MARKER,
        "## Task 6: merged training analysis",
        "",
        "Source: `data/train_imputed.csv` left joined to `data/restaurants.csv` on "
        "`restaurant_id`, then left joined to `data/customers.csv` on `customer_id` "
        "with `customers.city` dropped first.",
        "",
        "Assertions passed: zero `left_only` rows in `_merge_restaurant` and "
        "`_merge_customer`; one `city` column; row count unchanged.",
        "",
        "### Mean delivery time, order count and cancellation rate by city and weather",
        "",
        dataframe_to_markdown(by_city_weather),
        "",
        "### Percentage of orders with `delivery_time_min` above 60 by city",
        "",
        dataframe_to_markdown(late_by_city),
        "",
        f"Saved tables: `{BY_CITY_WEATHER_CSV.as_posix()}` and "
        f"`{LATE_BY_CITY_CSV.as_posix()}`.",
        END_MARKER,
    ]
    section = "\n".join(section_lines)

    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
    else:
        report = "# Part A Data Audit\n"

    if START_MARKER in report and END_MARKER in report:
        before, remainder = report.split(START_MARKER, 1)
        _, after = remainder.split(END_MARKER, 1)
        updated = before + section + after
    else:
        updated = report.rstrip("\n") + "\n\n" + section + "\n"

    REPORT_PATH.write_text(updated, encoding="utf-8")


def main():
    """Run Task 6, save both tables and document them in the audit report."""
    train, restaurants, customers = load_task6_data()
    merged = merge_training_data(train, restaurants, customers)

    print("merged rows:", len(merged))
    print("restaurant left_only rows:", int((merged["_merge_restaurant"] == "left_only").sum()))
    print("customer left_only rows:", int((merged["_merge_customer"] == "left_only").sum()))
    print("city columns:", [column for column in merged.columns if column == "city" or column.startswith("city_")])

    by_city_weather, late_by_city = build_pandas_tables(merged)

    print("\nMean delivery time, order count and cancellation rate by city and weather:")
    print(by_city_weather.to_string(index=False))
    print("\nPercentage of orders with delivery_time_min above 60 by city:")
    print(late_by_city.to_string(index=False))

    by_city_weather.to_csv(BY_CITY_WEATHER_CSV, index=False)
    late_by_city.to_csv(LATE_BY_CITY_CSV, index=False)
    write_task6_report(by_city_weather, late_by_city)

    print(f"\nsaved {BY_CITY_WEATHER_CSV}")
    print(f"saved {LATE_BY_CITY_CSV}")
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
