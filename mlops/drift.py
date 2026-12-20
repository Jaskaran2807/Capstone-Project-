"""Part E Task 5 drift detection for raw order inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

REFERENCE_PATH = Path("data/train.csv")
CURRENT_PATH = Path("data/test.csv")
NUMERIC_INPUTS = (
    "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "promo_used",
)
WEATHER_CATEGORIES = ("clear", "rain", "heavy_rain", "__missing__")
MODEL_FEATURES = {
    "items": True, "order_value_inr": True, "distance_km": True,
    "prep_time_min": False, "rider_load": False, "promo_used": True,
    "weather": True,
}
PSI_EPSILON = 1e-4


def drift_status(psi):
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def _numeric_edges(reference):
    values = pd.Series(reference).dropna().to_numpy(dtype=float)
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, 11))
    unique_edges = np.unique(quantiles)
    if len(unique_edges) <= 2:
        return np.array([-np.inf, np.inf]), 1
    edges = np.concatenate(([-np.inf], unique_edges[1:-1], [np.inf]))
    return edges, len(edges) - 1


def _shares(counts):
    shares = np.asarray(counts, dtype=float)
    shares /= shares.sum()
    return np.where(shares == 0, PSI_EPSILON, shares)


def _psi(expected_counts, actual_counts):
    expected = _shares(expected_counts)
    actual = _shares(actual_counts)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def numeric_drift(reference, actual, feature):
    reference_values = pd.Series(reference[feature]).dropna().to_numpy(float)
    actual_values = pd.Series(actual[feature]).dropna().to_numpy(float)
    edges, bin_count = _numeric_edges(reference_values)
    expected_counts, _ = np.histogram(reference_values, bins=edges)
    actual_counts, _ = np.histogram(actual_values, bins=edges)
    statistic, p_value = ks_2samp(reference_values, actual_values)
    psi = _psi(expected_counts, actual_counts)
    return {
        "feature": feature, "type": "numeric",
        "model_feature": MODEL_FEATURES[feature],
        "ks_statistic": float(statistic), "ks_p_value": float(p_value),
        "psi": psi, "bins_used": int(bin_count),
        "reference_non_missing": int(len(reference_values)),
        "actual_non_missing": int(len(actual_values)),
        "status": drift_status(psi),
    }


def weather_drift(reference, actual):
    reference_values = reference["weather"].astype("object").where(
        reference["weather"].notna(), "__missing__"
    )
    actual_values = actual["weather"].astype("object").where(
        actual["weather"].notna(), "__missing__"
    )
    expected_counts = [
        int((reference_values == category).sum())
        for category in WEATHER_CATEGORIES
    ]
    actual_counts = [
        int((actual_values == category).sum())
        for category in WEATHER_CATEGORIES
    ]
    psi = _psi(expected_counts, actual_counts)
    return {
        "feature": "weather", "type": "categorical",
        "model_feature": True, "categories": list(WEATHER_CATEGORIES),
        "psi": psi, "bins_used": len(WEATHER_CATEGORIES),
        "reference_counts": dict(zip(WEATHER_CATEGORIES, expected_counts)),
        "actual_counts": dict(zip(WEATHER_CATEGORIES, actual_counts)),
        "status": drift_status(psi),
    }


def compare(reference, actual):
    return [
        *(numeric_drift(reference, actual, feature) for feature in NUMERIC_INPUTS),
        weather_drift(reference, actual),
    ]


def shifted_test(test, seed=42):
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target_count = int(round(0.25 * len(shifted)))
    current_heavy = int(shifted["weather"].eq("heavy_rain").sum())
    needed = target_count - current_heavy
    candidates = shifted.index[~shifted["weather"].eq("heavy_rain")].to_numpy()
    if needed < 0 or needed > len(candidates):
        raise ValueError("cannot reach the requested heavy_rain share")
    chosen = np.random.default_rng(seed).choice(
        candidates, size=needed, replace=False
    )
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted, {
        "seed": seed, "rows": len(shifted),
        "target_heavy_rain_rows": target_count,
        "original_heavy_rain_rows": current_heavy,
        "relabelled_rows": int(needed),
        "final_heavy_rain_rows": int(shifted["weather"].eq("heavy_rain").sum()),
    }


def run(reference_path=REFERENCE_PATH, current_path=CURRENT_PATH):
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    shifted, shift_info = shifted_test(current)
    return {
        "reference": Path(reference_path).as_posix(),
        "comparisons": {
            "test": compare(reference, current),
            "shifted_test": compare(reference, shifted),
        },
        "shift": shift_info,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(run(), indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
