"""Executable Part E Task 6 Responsible AI checks."""

import json
from pathlib import Path

from mlops.responsible_ai import CSV_FILES, JSON_FILES, run


def main():
    result = run()
    fairness = result["fairness"]
    assert result["threshold"] == 0.1
    assert len(fairness["by_city"]) == 5
    assert 0 <= fairness["selection_ratio"] <= 1
    assert fairness["selection_ratio_flagged"] is True
    assert fairness["small_positive_count_warning"] is True
    assert result["privacy_inventory"]  # non-empty inventory
    files = {row["file"] for row in result["privacy_inventory"]}
    assert set(CSV_FILES).issubset(files)
    assert set(JSON_FILES).issubset(files)
    assert all(row["decision"] == "do not log" for row in result["privacy_inventory"])
    assert len(result["oversight"]["bands"]) == 3
    assert abs(sum(row["orders_per_1000"] for row in result["oversight"]["bands"]) - 1000) < 1e-9
    assert result["metrics"]["eta"]["rmse"] > 0
    assert 0 <= result["metrics"]["cancel_risk"]["pr_auc"] <= 1
    print("fairness cities: 5")
    print("selection ratio:", fairness["selection_ratio"])
    print("selection ratio flagged:", fairness["selection_ratio_flagged"])
    print("privacy inventory entries:", len(result["privacy_inventory"]))
    print("oversight bands: 3, orders per 1000 sum: 1000")
    print("model metrics and Responsible AI checks: passed")
    Path("docs/responsible_ai_results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
