"""Run Part A Task 7: NumPy verification of the Task 6 pandas tables.

Run from the repository root with:

    PYTHONPATH=. python scripts/partA_numpy_exercise.py

The script uses the same imputed training set as the earlier Part A tasks.
All calculations use NumPy Boolean masks and axis operations; no Python loop
iterates over individual orders.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPORT_PATH = Path("reports/partA_data_audit.md")
PANDAS_LATE_CSV = Path("reports/partA_late_orders_by_city.csv")
PANDAS_MEAN_CSV = Path("reports/partA_delivery_by_city_weather.csv")

TOLERANCE = 1e-6
START_MARKER = "<!-- TASK7_START -->"
END_MARKER = "<!-- TASK7_END -->"


def load_inputs():
    """Load the imputed training data and the saved Task 6 pandas tables."""
    train = pd.read_csv("data/train_imputed.csv")
    late_pandas = pd.read_csv(PANDAS_LATE_CSV)
    mean_pandas = pd.read_csv(PANDAS_MEAN_CSV)

    assert set(["delivery_time_min", "city", "weather"]).issubset(train.columns), (
        "Training data must contain delivery_time_min, city and weather."
    )
    assert list(late_pandas.columns) == [
        "city",
        "orders_above_60",
        "total_orders",
        "pct_delivery_time_above_60",
    ], "Unexpected Task 6 late-order table columns."
    assert list(mean_pandas.columns) == [
        "city",
        "weather",
        "mean_delivery_time_min",
        "order_count",
        "cancellation_rate",
    ], "Unexpected Task 6 city/weather table columns."

    return train, late_pandas, mean_pandas


def make_numpy_arrays(train):
    """Convert the three required columns to NumPy arrays."""
    delivery_time = train["delivery_time_min"].to_numpy(dtype=float)
    city = train["city"].to_numpy()
    weather = train["weather"].to_numpy()
    return delivery_time, city, weather


def numpy_percentage_by_city(delivery_time, city):
    """Compute late-order percentages using a Boolean mask and axis sum."""
    city_labels = np.sort(np.unique(city))

    # Shape: (orders, cities). Each column selects one city.
    city_mask = city[:, None] == city_labels[None, :]
    late_mask = delivery_time > 60

    # Summing down axis 0 counts late and total orders for each city.
    late_counts = (city_mask & late_mask[:, None]).sum(axis=0)
    total_counts = city_mask.sum(axis=0)
    assert (total_counts > 0).all(), "Every city must contain at least one order."

    percentages = late_counts / total_counts * 100.0
    return city_labels, percentages, late_counts, total_counts


def numpy_mean_matrix(delivery_time, city, weather):
    """Compute the 5 x 3 mean matrix with 3-D Boolean masks and axis sums."""
    city_labels = np.sort(np.unique(city))
    weather_labels = np.sort(np.unique(weather))

    # Shapes: (orders, cities, 1) and (orders, 1, weather values).
    # Broadcasting them together gives one Boolean cell per city/weather pair.
    city_mask = city[:, None, None] == city_labels[None, :, None]
    weather_mask = weather[:, None, None] == weather_labels[None, None, :]
    group_mask = city_mask & weather_mask

    # Summing axis 0 collapses the order dimension into a city x weather matrix.
    sums = np.where(group_mask, delivery_time[:, None, None], 0.0).sum(axis=0)
    counts = group_mask.sum(axis=0)
    assert city_labels.size == 5, "Expected five cities for the 5 x 3 matrix."
    assert weather_labels.size == 3, "Expected three weather values for the 5 x 3 matrix."
    assert (counts > 0).all(), "Every city/weather pair must contain at least one order."

    means = sums / counts
    return city_labels, weather_labels, means, counts


def compare_percentage_table(city_labels, percentages, late_pandas):
    """Align NumPy percentages with the Task 6 pandas table and assert closeness."""
    numpy_table = pd.DataFrame(
        {"city": city_labels, "pct_numpy": percentages}
    )
    comparison = numpy_table.merge(
        late_pandas[["city", "pct_delivery_time_above_60"]],
        on="city",
        how="inner",
        validate="one_to_one",
    )
    assert len(comparison) == len(city_labels), "Not all cities were compared."

    comparison["abs_diff"] = (
        comparison["pct_numpy"] - comparison["pct_delivery_time_above_60"]
    ).abs()
    max_diff = float(comparison["abs_diff"].max())
    assert max_diff <= TOLERANCE, (
        f"Late-order percentage difference {max_diff} exceeds {TOLERANCE}."
    )
    return comparison, max_diff


def compare_mean_matrix(city_labels, weather_labels, means, mean_pandas):
    """Align NumPy means with the Task 6 pandas table and assert closeness."""
    pandas_matrix = (
        mean_pandas.pivot(
            index="city", columns="weather", values="mean_delivery_time_min"
        )
        .reindex(index=city_labels, columns=weather_labels)
    )
    assert not pandas_matrix.isna().any().any(), (
        "The Task 6 table is missing a city/weather mean."
    )
    assert means.shape == (5, 3), f"Expected shape (5, 3), got {means.shape}."

    absolute_differences = np.abs(means - pandas_matrix.to_numpy())
    max_diff = float(absolute_differences.max())
    assert max_diff <= TOLERANCE, (
        f"Mean delivery time difference {max_diff} exceeds {TOLERANCE}."
    )
    return pandas_matrix, max_diff


def _format_number(value):
    """Format a float for readable Markdown output."""
    return f"{float(value):.12f}"


def _percentage_table_to_markdown(comparison):
    lines = [
        "| city | numpy_percentage | pandas_percentage | absolute_difference |",
        "|---|---:|---:|---:|",
    ]
    for _, row in comparison.iterrows():
        lines.append(
            "| {city} | {numpy_value} | {pandas_value} | {diff} |".format(
                city=row["city"],
                numpy_value=_format_number(row["pct_numpy"]),
                pandas_value=_format_number(row["pct_delivery_time_above_60"]),
                diff=_format_number(row["abs_diff"]),
            )
        )
    return "\n".join(lines)


def _matrix_to_markdown(city_labels, weather_labels, means):
    header = "| city | " + " | ".join(weather_labels) + " |"
    separator = "|---|" + "|".join("---:" for _ in weather_labels) + "|"
    lines = [header, separator]
    for row_index, city in enumerate(city_labels):
        values = [_format_number(value) for value in means[row_index]]
        lines.append(f"| {city} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_task7_report(
    comparison,
    pct_max_diff,
    city_labels,
    weather_labels,
    means,
    matrix_max_diff,
):
    """Append the Task 7 methodology and actual results to the audit report."""
    section_lines = [
        START_MARKER,
        "## Task 7: NumPy verification of the pandas tables",
        "",
        "Methodology: loaded the same `data/train_imputed.csv` used in Task 5, "
        "then converted `delivery_time_min`, `city` and `weather` with "
        "`.to_numpy()`. No Python loop iterated over orders. A `(orders, cities)` "
        "Boolean mask plus `delivery_time_min > 60` and `sum(axis=0)` produced the "
        "per-city percentages. A `(orders, cities, weather values)` Boolean mask "
        "plus `sum(axis=0)` produced the 5 x 3 mean-delivery-time matrix. Both "
        "NumPy results were aligned by city and weather label with the Task 6 "
        "pandas tables and asserted to agree within `1e-6`.",
        "",
        "### NumPy vs pandas: percentage of orders with delivery time above 60",
        "",
        _percentage_table_to_markdown(comparison),
        "",
        f"Maximum absolute difference: {pct_max_diff:.12f}",
        "",
        "### NumPy 5 x 3 matrix: mean delivery time by city and weather",
        "",
        "Rows are cities and columns are weather values.",
        "",
        _matrix_to_markdown(city_labels, weather_labels, means),
        "",
        f"Maximum absolute difference vs pandas: {matrix_max_diff:.12f}",
        "",
        f"Both assertions passed with tolerance {TOLERANCE}.",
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
    """Run Task 7 and print the maximum absolute differences."""
    train, late_pandas, mean_pandas = load_inputs()
    delivery_time, city, weather = make_numpy_arrays(train)

    print("NumPy array shapes:")
    print(
        f"  delivery_time_min={delivery_time.shape}, "
        f"city={city.shape}, weather={weather.shape}"
    )

    city_labels, percentages, late_counts, total_counts = numpy_percentage_by_city(
        delivery_time, city
    )
    weather_labels, means, group_counts = None, None, None
    city_labels_matrix, weather_labels, means, group_counts = numpy_mean_matrix(
        delivery_time, city, weather
    )
    assert np.array_equal(city_labels, city_labels_matrix), (
        "City labels must match between the two NumPy calculations."
    )

    comparison, pct_max_diff = compare_percentage_table(
        city_labels, percentages, late_pandas
    )
    pandas_matrix, matrix_max_diff = compare_mean_matrix(
        city_labels, weather_labels, means, mean_pandas
    )

    print("\nNumPy percentages compared with Task 6 pandas table:")
    print(comparison.to_string(index=False))
    print(f"\nmax abs diff - percentage by city: {pct_max_diff:.12f}")

    print("\nNumPy 5 x 3 mean delivery time matrix (rows=city, columns=weather):")
    print(
        pd.DataFrame(means, index=city_labels, columns=weather_labels)
        .to_string()
    )
    print(f"\nmax abs diff - mean delivery matrix: {matrix_max_diff:.12f}")
    print(f"assertions passed: both <= {TOLERANCE}")

    write_task7_report(
        comparison,
        pct_max_diff,
        city_labels,
        weather_labels,
        means,
        matrix_max_diff,
    )
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
