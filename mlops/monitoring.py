"""Structured prediction logging and in-process monitoring metrics."""

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path("logs/predictions.jsonl")


class PredictionMonitoring:
    """Thread-safe counters, gauge and latency distribution."""

    def __init__(self, log_path=LOG_PATH):
        self.log_path = Path(log_path)
        self._lock = threading.Lock()
        self.reset()

    def reset(self, clear_log=False):
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self._cancel_flags = deque(maxlen=100)
            self._latencies_ms = []
            if clear_log and self.log_path.exists():
                self.log_path.unlink()

    def record_error(self):
        with self._lock:
            self.total_errors += 1

    def record_prediction(
        self,
        *,
        model_version,
        endpoint,
        prediction,
        confidence,
        latency_ms,
        cancel_flag=None,
    ):
        """Record safe operational fields and update all metrics."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": str(model_version),
            "endpoint": str(endpoint),
            "prediction": prediction,
            "confidence": float(confidence),
            "latency_ms": float(latency_ms),
        }
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
            self.total_predictions += 1
            if cancel_flag is not None:
                self._cancel_flags.append(bool(cancel_flag))
            self._latencies_ms.append(float(latency_ms))

    def snapshot(self):
        """Return current counters, gauge and latency distribution summary."""
        with self._lock:
            latencies = list(self._latencies_ms)
            if latencies:
                ordered = sorted(latencies)

                def percentile(percent):
                    index = (len(ordered) - 1) * percent / 100
                    lower = int(index)
                    upper = min(lower + 1, len(ordered) - 1)
                    weight = index - lower
                    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight

                distribution = {
                    "count": len(ordered),
                    "p50_ms": percentile(50),
                    "p95_ms": percentile(95),
                    "p99_ms": percentile(99),
                }
            else:
                distribution = {
                    "count": 0,
                    "p50_ms": 0.0,
                    "p95_ms": 0.0,
                    "p99_ms": 0.0,
                }
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_share_last_100": (
                    sum(self._cancel_flags) / len(self._cancel_flags)
                    if self._cancel_flags
                    else 0.0
                ),
                "latency_distribution_ms": distribution,
            }


monitoring = PredictionMonitoring()


def elapsed_ms(start):
    """Return elapsed monotonic time in milliseconds."""
    return (time.perf_counter() - start) * 1000.0
