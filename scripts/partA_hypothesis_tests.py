"""Run Part A Task 9: hypothesis tests and confidence interval.

Run from the repository root with:

    PYTHONPATH=. python scripts/partA_hypothesis_tests.py

Only ``data/train_imputed.csv`` is used. Random samples use seed 42. The
script appends a new Task 9 section to reports/partA_data_audit.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPORT_PATH = Path("reports/partA_data_audit.md")
TRAIN_PATH = "data/train_imputed.csv"

ALPHA = 0.05
SEED = 42
SAMPLE_SIZE = 500
START_MARKER = "<!-- TASK9_START -->"
END_MARKER = "<!-- TASK9_END -->"


def load_training_set():
    """Load the imputed training set and check required columns."""
    train = pd.read_csv(TRAIN_PATH)
    required = [
        "weather",
        "city",
        "payment_mode",
        "cancelled",
        "delivery_time_min",
    ]
    assert set(required).issubset(train.columns), "Training set is missing a required column."
    assert train[required].isna().sum().sum() == 0, "Required columns must be fully imputed."
    assert set(train["weather"].unique()) >= {"clear", "rain"}, (
        "Both clear and rain weather groups are required."
    )
    assert train["city"].nunique() == 5, "Expected exactly five cities."
    return train


def weather_normality_and_comparison(train):
    """Run Shapiro-Wilk tests, then choose t-test or Mann-Whitney."""
    clear_sample = train.loc[train["weather"] == "clear"].sample(
        n=SAMPLE_SIZE, random_state=SEED
    )
    rain_sample = train.loc[train["weather"] == "rain"].sample(
        n=SAMPLE_SIZE, random_state=SEED
    )
    assert len(clear_sample) == SAMPLE_SIZE and len(rain_sample) == SAMPLE_SIZE

    clear_values = clear_sample["delivery_time_min"].to_numpy(dtype=float)
    rain_values = rain_sample["delivery_time_min"].to_numpy(dtype=float)

    clear_shapiro = stats.shapiro(clear_values)
    rain_shapiro = stats.shapiro(rain_values)

    both_normal = (
        clear_shapiro.pvalue >= ALPHA and rain_shapiro.pvalue >= ALPHA
    )
    if both_normal:
        comparison_name = "Independent two-sample Welch t-test"
        comparison = stats.ttest_ind(clear_values, rain_values, equal_var=False)
    else:
        comparison_name = "Mann-Whitney U test"
        comparison = stats.mannwhitneyu(
            clear_values, rain_values, alternative="two-sided"
        )

    assert 0 <= clear_shapiro.pvalue <= 1 and 0 <= rain_shapiro.pvalue <= 1
    assert 0 <= comparison.pvalue <= 1

    if comparison.pvalue < ALPHA:
        if clear_values.mean() < rain_values.mean():
            decision = (
                "Reject H0: rain-weather orders have significantly longer delivery "
                "times than clear-weather orders in this sample."
            )
        else:
            decision = (
                "Reject H0: clear-weather orders have significantly longer delivery "
                "times than rain-weather orders in this sample."
            )
    else:
        decision = (
            "Fail to reject H0: there is no statistically significant evidence that "
            "clear- and rain-weather delivery times differ."
        )

    return {
        "clear_sample": clear_values,
        "rain_sample": rain_values,
        "clear_shapiro": clear_shapiro,
        "rain_shapiro": rain_shapiro,
        "both_normal": both_normal,
        "comparison_name": comparison_name,
        "comparison": comparison,
        "decision": decision,
    }


def city_delivery_test(train, both_normal):
    """Compare delivery time across the five cities."""
    city_groups = [
        group["delivery_time_min"].to_numpy(dtype=float)
        for _, group in train.groupby("city")
    ]
    assert len(city_groups) == 5, "Expected five city groups."

    if both_normal:
        test_name = "One-way ANOVA"
        result = stats.f_oneway(*city_groups)
        justification = (
            "Both weather samples passed Shapiro-Wilk, so ANOVA was used."
        )
    else:
        test_name = "Kruskal-Wallis H test"
        result = stats.kruskal(*city_groups)
        justification = (
            "At least one Shapiro-Wilk test rejected normality, so the "
            "non-parametric Kruskal-Wallis test was used instead of ANOVA."
        )

    assert 0 <= result.pvalue <= 1
    if result.pvalue < ALPHA:
        decision = (
            "Reject H0: delivery-time performance differs by city, so city-level "
            "operations should be reviewed separately."
        )
    else:
        decision = (
            "Fail to reject H0: there is no statistically significant evidence that "
            "delivery-time performance differs across the five cities."
        )

    return {
        "test_name": test_name,
        "result": result,
        "justification": justification,
        "decision": decision,
        "city_means": train.groupby("city")["delivery_time_min"].mean(),
    }


def payment_cancellation_test(train):
    """Run a chi-square test of independence for payment mode and cancellation."""
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    assert set(observed.columns) == {0, 1}, "Expected cancelled values 0 and 1."

    chi2, pvalue, dof, expected_values = stats.chi2_contingency(observed)
    expected = pd.DataFrame(
        expected_values, index=observed.index, columns=observed.columns
    )
    assert (expected.to_numpy() >= 5).all(), "Expected counts should be at least 5."
    assert dof == (observed.shape[0] - 1) * (observed.shape[1] - 1)
    assert 0 <= pvalue <= 1

    if pvalue < ALPHA:
        decision = (
            "Reject H0: cancellation is associated with payment mode in this data; "
            "this helps target operational checks but does not prove causation."
        )
    else:
        decision = (
            "Fail to reject H0: there is no statistically significant association "
            "between payment mode and cancellation."
        )

    causation_note = (
        "A significant association does not prove that payment mode causes "
        "cancellation because other factors, such as rider load, distance or "
        "customer behaviour, may influence both variables."
    )

    return {
        "observed": observed,
        "expected": expected,
        "chi2": chi2,
        "pvalue": pvalue,
        "dof": dof,
        "decision": decision,
        "causation_note": causation_note,
    }


def confidence_interval(train):
    """Compute the required 95% CI for mean delivery time."""
    values = train["delivery_time_min"].to_numpy(dtype=float)
    n = int(values.size)
    mean = float(values.mean())
    sample_std = float(values.std(ddof=1))
    margin = 1.96 * sample_std / np.sqrt(n)
    lower = mean - margin
    upper = mean + margin

    assert n > 0 and sample_std > 0 and margin > 0
    assert lower < mean < upper

    interpretation = (
        "If we repeatedly drew samples of this size and built intervals this way, "
        "about 95% of those intervals would contain the true mean delivery time; "
        "this interval is a plausible range for that population mean."
    )
    type_i = (
        "For test 1, a Type I error would mean concluding that clear- and "
        "rain-weather delivery times differ when they truly do not."
    )
    type_ii = (
        "For test 1, a Type II error would mean failing to detect a real difference "
        "between clear- and rain-weather delivery times."
    )

    return {
        "mean": mean,
        "std": sample_std,
        "n": n,
        "margin": margin,
        "lower": lower,
        "upper": upper,
        "interpretation": interpretation,
        "type_i": type_i,
        "type_ii": type_ii,
    }


def _format_number(value):
    return f"{float(value):.6f}"


def _format_p(value):
    value = float(value)
    return f"{value:.6e}" if value < 1e-4 else f"{value:.6f}"


def _test_table(rows):
    """Build a Markdown table from test-result dictionaries."""
    columns = [
        "test",
        "H0",
        "H1",
        "test_statistic",
        "p_value",
        "alpha",
        "decision",
    ]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for row in rows:
        values = [str(row[column]).replace("|", "\\|") for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _frequency_table(frame, index_name):
    """Build a Markdown table for observed or expected frequencies."""
    columns = [index_name] + [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join("---" for _ in columns) + "|"]
    for index, row in frame.iterrows():
        values = [str(index)] + [_format_number(value) for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_task9_report(weather, city, payment, interval):
    """Append the Task 9 results to the audit report."""
    normality_rows = [
        {
            "test": f"Shapiro-Wilk ({weather['clear_sample'].size} clear sample)",
            "H0": "Clear-weather sample is drawn from a normal distribution.",
            "H1": "Clear-weather sample is not drawn from a normal distribution.",
            "test_statistic": _format_number(weather["clear_shapiro"].statistic),
            "p_value": _format_p(weather["clear_shapiro"].pvalue),
            "alpha": _format_number(ALPHA),
            "decision": (
                "Reject H0: the clear-weather sample is not normal."
                if weather["clear_shapiro"].pvalue < ALPHA
                else "Fail to reject H0: no evidence against normality."
            ),
        },
        {
            "test": f"Shapiro-Wilk ({weather['rain_sample'].size} rain sample)",
            "H0": "Rain-weather sample is drawn from a normal distribution.",
            "H1": "Rain-weather sample is not drawn from a normal distribution.",
            "test_statistic": _format_number(weather["rain_shapiro"].statistic),
            "p_value": _format_p(weather["rain_shapiro"].pvalue),
            "alpha": _format_number(ALPHA),
            "decision": (
                "Reject H0: the rain-weather sample is not normal."
                if weather["rain_shapiro"].pvalue < ALPHA
                else "Fail to reject H0: no evidence against normality."
            ),
        },
        {
            "test": weather["comparison_name"],
            "H0": "Clear- and rain-weather delivery-time distributions are the same.",
            "H1": "Clear- and rain-weather delivery-time distributions differ.",
            "test_statistic": _format_number(weather["comparison"].statistic),
            "p_value": _format_p(weather["comparison"].pvalue),
            "alpha": _format_number(ALPHA),
            "decision": weather["decision"],
        },
        {
            "test": city["test_name"],
            "H0": "Delivery-time distributions are the same across all five cities.",
            "H1": "At least one city has a different delivery-time distribution.",
            "test_statistic": _format_number(city["result"].statistic),
            "p_value": _format_p(city["result"].pvalue),
            "alpha": _format_number(ALPHA),
            "decision": city["decision"],
        },
        {
            "test": "Chi-square test of independence",
            "H0": "payment_mode and cancelled are independent.",
            "H1": "payment_mode and cancelled are associated.",
            "test_statistic": _format_number(payment["chi2"]),
            "p_value": _format_p(payment["pvalue"]),
            "alpha": _format_number(ALPHA),
            "decision": payment["decision"],
        },
    ]

    section_lines = [
        START_MARKER,
        "## Task 9: hypothesis tests and confidence interval",
        "",
        "All tests use only `data/train_imputed.csv`. Random weather samples use seed "
        f"{SEED}. Every test uses significance level {ALPHA}.",
        "",
        "### Test summaries",
        "",
        _test_table(normality_rows),
        "",
        "### Weather comparison details",
        "",
        f"Shapiro-Wilk result: clear W={_format_number(weather['clear_shapiro'].statistic)}, "
        f"p={_format_p(weather['clear_shapiro'].pvalue)}; rain "
        f"W={_format_number(weather['rain_shapiro'].statistic)}, "
        f"p={_format_p(weather['rain_shapiro'].pvalue)}. Because both samples look normal: "
        f"{weather['both_normal']}, the selected test was {weather['comparison_name']}.",
        "",
        f"Clear sample mean: {_format_number(weather['clear_sample'].mean())} minutes; "
        f"rain sample mean: {_format_number(weather['rain_sample'].mean())} minutes.",
        "",
        "### City comparison details",
        "",
        city["justification"],
        "",
        "| city | mean_delivery_time_min |",
        "|---|---:|",
    ]
    for city_name, mean_value in city["city_means"].items():
        section_lines.append(f"| {city_name} | {_format_number(mean_value)} |")

    section_lines.extend(
        [
            "",
            "### Chi-square frequency tables",
            "",
            "Observed frequencies:",
            "",
            _frequency_table(payment["observed"], "payment_mode"),
            "",
            "Expected frequencies under independence:",
            "",
            _frequency_table(payment["expected"], "payment_mode"),
            "",
            f"Degrees of freedom: {payment['dof']}.",
            "",
            payment["causation_note"],
            "",
            "### 95% confidence interval for mean delivery time",
            "",
            "| mean (x-bar) | s | n | 1.96 x s / sqrt(n) | lower | upper |",
            "|---:|---:|---:|---:|---:|---:|",
            "| {mean} | {std} | {n} | {margin} | {lower} | {upper} |".format(
                mean=_format_number(interval["mean"]),
                std=_format_number(interval["std"]),
                n=interval["n"],
                margin=_format_number(interval["margin"]),
                lower=_format_number(interval["lower"]),
                upper=_format_number(interval["upper"]),
            ),
            "",
            interval["interpretation"],
            "",
            interval["type_i"],
            "",
            interval["type_ii"],
            END_MARKER,
        ]
    )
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
    """Run Task 9 and print the computed statistics."""
    train = load_training_set()
    weather = weather_normality_and_comparison(train)
    city = city_delivery_test(train, weather["both_normal"])
    payment = payment_cancellation_test(train)
    interval = confidence_interval(train)

    print(f"Shapiro clear: W={weather['clear_shapiro'].statistic:.6f}, "
          f"p={_format_p(weather['clear_shapiro'].pvalue)}")
    print(f"Shapiro rain: W={weather['rain_shapiro'].statistic:.6f}, "
          f"p={_format_p(weather['rain_shapiro'].pvalue)}")
    print(f"both normal at alpha={ALPHA}: {weather['both_normal']}")
    print(f"weather test: {weather['comparison_name']}, "
          f"statistic={weather['comparison'].statistic:.6f}, "
          f"p={_format_p(weather['comparison'].pvalue)}")
    print(weather["decision"])

    print(f"city test: {city['test_name']}, "
          f"statistic={city['result'].statistic:.6f}, "
          f"p={_format_p(city['result'].pvalue)}")
    print(city["decision"])

    print(f"chi-square: statistic={payment['chi2']:.6f}, "
          f"p={_format_p(payment['pvalue'])}, dof={payment['dof']}")
    print(payment["decision"])

    print(
        "95% CI: mean={:.6f}, s={:.6f}, n={}, margin={:.6f}, lower={:.6f}, upper={:.6f}".format(
            interval["mean"],
            interval["std"],
            interval["n"],
            interval["margin"],
            interval["lower"],
            interval["upper"],
        )
    )

    write_task9_report(weather, city, payment, interval)
    print(f"updated {REPORT_PATH}")


if __name__ == "__main__":
    main()
