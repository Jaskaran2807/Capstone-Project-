"""Part E Task 6 Responsible AI calculations and report artefacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

TEST_PATH = Path("data/test.csv")
THRESHOLD_PATH = Path("models/cancel_threshold.json")
ETA_PATH = Path("models/eta_pipeline.joblib")
CANCEL_PATH = Path("models/cancel_pipeline.joblib")
FN_COST = 120
FP_COST = 15

CSV_FILES = (
    "orders.csv", "customers.csv", "restaurants.csv",
    "interactions.csv", "tickets.csv", "anomaly_truth.csv",
)
JSON_FILES = ("help_center.json", "golden_set.json", "oos_questions.json")


def _safe_divide(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0


def fairness(test, probabilities, threshold):
    """Calculate per-city selection and error-rate fairness metrics."""
    labels = test["cancelled"].to_numpy(int)
    predicted = (probabilities >= threshold).astype(int)
    rows = []
    for city, group in test.assign(_prob=probabilities, _pred=predicted).groupby(
        "city", sort=True
    ):
        y = group["cancelled"].to_numpy(int)
        p = group["_pred"].to_numpy(int)
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        tn = int(((p == 0) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        rows.append({
            "city": city, "n": len(y), "positives": int(y.sum()),
            "selection_rate": _safe_divide(p.sum(), len(y)),
            "true_positive_rate": _safe_divide(tp, tp + fn),
            "false_positive_rate": _safe_divide(fp, fp + tn),
            "precision": _safe_divide(tp, tp + fp),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
    selection = [row["selection_rate"] for row in rows]
    tpr = [row["true_positive_rate"] for row in rows]
    return {
        "threshold": threshold,
        "by_city": rows,
        "demographic_parity_difference": max(selection) - min(selection),
        "equal_opportunity_difference": max(tpr) - min(tpr),
        "selection_ratio": min(selection) / max(selection) if max(selection) else 0.0,
        "selection_ratio_flagged": (
            min(selection) / max(selection) < 0.80 if max(selection) else True
        ),
        "small_positive_count_warning": True,
    }


def privacy_inventory():
    """Classify every present generated-data CSV column and JSON key."""
    rows = []
    direct_names = {
        "order_id", "customer_id", "restaurant_id", "user_id", "ticket_id",
        "question_id", "doc_id",
    }
    quasi_names = {
        "order_ts", "city", "items", "order_value_inr", "distance_km",
        "prep_time_min", "rider_load", "weather", "payment_mode",
        "monthly_orders", "avg_order_value_inr", "promo_share",
        "late_night_share", "rating", "price_tier", "cuisine",
    }

    def add(file_name, key, kind, decision, reason):
        rows.append({
            "file": file_name, "key_or_column": key, "classification": kind,
            "decision": decision, "reason": reason,
        })

    for file_name in CSV_FILES:
        frame = pd.read_csv(Path("data") / file_name)
        for column in frame.columns:
            if column in direct_names:
                add(file_name, column, "direct identifier", "do not log",
                    "Stable entity or record identifier can link records.")
            elif column in quasi_names:
                add(file_name, column, "quasi-identifier", "do not log",
                    "Attribute or combination can narrow or re-identify a row.")
            else:
                add(file_name, column, "non-identifying", "do not log",
                    "Outcome, flag, or content field is unnecessary in prediction logs.")
    for file_name in JSON_FILES:
        path = Path("data") / file_name
        value = json.loads(path.read_text(encoding="utf-8"))
        keys = set()
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                keys.update(item.keys())
        for key in sorted(keys):
            if key in direct_names:
                kind, reason = "direct identifier", "Stable document or question identifier."
            elif key in {"question", "text"}:
                kind, reason = "quasi-identifier", "Free text may contain identifying details."
            else:
                kind, reason = "non-identifying", "Metadata or label without identity."
            add(file_name, key, kind, "do not log", reason)
    return rows


def model_metrics(test, eta, cancel, probabilities):
    y_eta = test["delivery_time_min"].to_numpy(float)
    eta_pred = np.asarray(eta.predict(test), dtype=float)
    y_cancel = test["cancelled"].to_numpy(int)
    cancel_pred = (probabilities >= 0.1).astype(int)
    eta_by_city = {}
    cancel_by_city = {}
    for city, group in test.groupby("city", sort=True):
        index = group.index.to_numpy()
        yp = eta_pred[index]
        yt = y_eta[index]
        yc = y_cancel[index]
        pc = cancel_pred[index]
        eta_by_city[city] = {
            "n": len(group),
            "rmse": float(mean_squared_error(yt, yp) ** 0.5),
            "mae": float(mean_absolute_error(yt, yp)),
        }
        cancel_by_city[city] = {
            "n": len(group),
            "precision": float(precision_score(yc, pc, zero_division=0)),
            "recall": float(recall_score(yc, pc, zero_division=0)),
            "f1": float(f1_score(yc, pc, zero_division=0)),
        }
    return {
        "eta": {
            "rmse": float(mean_squared_error(y_eta, eta_pred) ** 0.5),
            "mae": float(mean_absolute_error(y_eta, eta_pred)),
            "by_city": eta_by_city,
        },
        "cancel_risk": {
            "threshold": 0.1,
            "precision": float(precision_score(y_cancel, cancel_pred)),
            "recall": float(recall_score(y_cancel, cancel_pred)),
            "f1": float(f1_score(y_cancel, cancel_pred)),
            "pr_auc": float(average_precision_score(y_cancel, probabilities)),
            "by_city": cancel_by_city,
        },
    }


def oversight(test, probabilities):
    """Scale the three policy bands to 1,000 test-like orders."""
    bands = (
        ("no action", probabilities < 0.1),
        ("proactive confirmation message",
         (probabilities >= 0.1) & (probabilities < 0.5)),
        ("human support call", probabilities >= 0.5),
    )
    rows = []
    n = len(test)
    y = test["cancelled"].to_numpy(int)
    for name, mask in bands:
        count = int(mask.sum())
        # Cost contribution uses the established FN/FP business costs.
        predicted_positive = probabilities[mask] >= 0.1
        fn = int(((y[mask] == 1) & ~predicted_positive).sum())
        fp = int(((y[mask] == 0) & predicted_positive).sum())
        rows.append({
            "band": name,
            "threshold_rule": "<0.10" if name == "no action"
            else "0.10–<0.50" if name.startswith("proactive") else ">=0.50",
            "action": name,
            "orders_per_1000": count / n * 1000,
            "observed_cancel_rate": _safe_divide(y[mask].sum(), count),
            "fn_cost_inr_per_1000": fn * FN_COST / n * 1000,
            "fp_cost_inr_per_1000": fp * FP_COST / n * 1000,
        })
    return {
        "bands": rows,
        "cost_basis": "Existing sweep costs: INR 120 per FN and INR 15 per FP; staffing cost was not provided.",
    }


def run():
    test = pd.read_csv(TEST_PATH)
    eta = joblib.load(ETA_PATH)
    cancel = joblib.load(CANCEL_PATH)
    threshold = float(json.loads(THRESHOLD_PATH.read_text())["selected_threshold"])
    probabilities = cancel.predict_proba(test)[:, 1]
    result = {
        "threshold": threshold,
        "fairness": fairness(test, probabilities, threshold),
        "metrics": model_metrics(test, eta, cancel, probabilities),
        "privacy_inventory": privacy_inventory(),
        "oversight": oversight(test, probabilities),
    }
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, sort_keys=True))
