"""Executable Task 4 logging and monitoring checks."""

import json
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_PATH, monitoring


def request_from_row(row):
    return {
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    }


def main():
    test = pd.read_csv("data/test.csv").dropna(
        subset=[
            "restaurant_id",
            "order_ts",
            "city",
            "items",
            "order_value_inr",
            "distance_km",
            "weather",
            "payment_mode",
            "promo_used",
        ]
    )
    body = request_from_row(test.iloc[0])
    monitoring.reset(clear_log=True)
    with TestClient(app) as client:
        for _ in range(100):
            assert client.post("/predict/eta", json=body).status_code == 200
        for _ in range(100):
            assert client.post("/predict/cancel-risk", json=body).status_code == 200

    snapshot = monitoring.snapshot()
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 200
    allowed_keys = {
        "timestamp",
        "model_version",
        "endpoint",
        "prediction",
        "confidence",
        "latency_ms",
    }
    events = [json.loads(line) for line in lines]
    assert all(set(event) == allowed_keys for event in events)
    assert all(isinstance(event["confidence"], float) for event in events)
    assert all(event["latency_ms"] >= 0 for event in events)
    assert all("request" not in event and "body" not in event for event in events)
    assert snapshot["total_predictions"] == 200
    assert snapshot["total_errors"] == 0
    assert 0.0 <= snapshot["cancel_flag_share_last_100"] <= 1.0
    assert snapshot["latency_distribution_ms"]["count"] == 200
    assert all(
        snapshot["latency_distribution_ms"][name] >= 0
        for name in ("p50_ms", "p95_ms", "p99_ms")
    )
    print("simulated requests: 200")
    print("monitoring snapshot:", json.dumps(snapshot, sort_keys=True))
    print("log lines:", len(lines))
    print("privacy-safe keys: passed")
    print("sample log lines:")
    for line in lines[:20]:
        print(line)


if __name__ == "__main__":
    main()
