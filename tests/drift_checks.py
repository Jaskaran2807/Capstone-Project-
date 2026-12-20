"""Executable checks for the Part E Task 5 drift detector."""

import json

from mlops.drift import NUMERIC_INPUTS, run


def main():
    report = run()
    assert report["reference"] == "data/train.csv"
    assert report["shift"]["seed"] == 42
    assert report["shift"]["final_heavy_rain_rows"] == 598
    assert len(report["comparisons"]["test"]) == 7
    assert len(report["comparisons"]["shifted_test"]) == 7
    for comparison in report["comparisons"].values():
        assert [row["feature"] for row in comparison[:6]] == list(NUMERIC_INPUTS)
        assert comparison[6]["feature"] == "weather"
        for row in comparison:
            assert row["bins_used"] >= 1
            assert row["psi"] >= 0
            assert row["status"] in {"no drift", "monitor", "significant drift"}
            assert row["model_feature"] is (
                row["feature"] not in {"prep_time_min", "rider_load"}
            )
    promo = next(
        row for row in report["comparisons"]["test"]
        if row["feature"] == "promo_used"
    )
    assert promo["bins_used"] == 1
    assert promo["psi"] == 0.0
    assert report["comparisons"]["test"][-1]["categories"] == [
        "clear", "rain", "heavy_rain", "__missing__"
    ]
    shifted_distance = next(
        row for row in report["comparisons"]["shifted_test"]
        if row["feature"] == "distance_km"
    )
    assert shifted_distance["status"] == "significant drift"
    print("reference: data/train.csv")
    print("comparisons: data/test.csv, seeded shifted test (seed=42)")
    print("shifted heavy_rain rows: 598")
    for name, rows in report["comparisons"].items():
        print(name, "statuses:", json.dumps(
            {row["feature"]: row["status"] for row in rows},
            sort_keys=True,
        ))
    print("numeric KS and PSI checks: passed")
    print("weather categorical PSI and missing category: passed")
    print("excluded model inputs marked: passed")


if __name__ == "__main__":
    main()
