"""In-process telemetry: rolling latency/error/fallback stats and a live feature-drift window."""
from __future__ import annotations

import threading
from collections import deque

import numpy as np
import pandas as pd

from src import monitoring

MIN_ROWS_FOR_DRIFT = 200


class Telemetry:
    def __init__(self, reference: dict | None, validation_alert_rate: float | None, window: int = 5000):
        self.reference = reference
        self.validation_alert_rate = validation_alert_rate
        self._lock = threading.Lock()
        self.latencies = deque(maxlen=window)
        self.requests = self.errors_5xx = self.errors_4xx = 0
        self.predictions = self.positives = self.fallback_predictions = 0
        self.features = deque(maxlen=window)

    def record_request(self, latency_ms: float, status: int) -> None:
        with self._lock:
            self.requests += 1
            self.latencies.append(latency_ms)
            if status >= 500:
                self.errors_5xx += 1
            elif status >= 400:
                self.errors_4xx += 1

    def record_predictions(self, preds: pd.DataFrame, feats: pd.DataFrame) -> None:
        with self._lock:
            self.predictions += len(preds)
            self.positives += int(preds["is_fraud"].sum())
            self.fallback_predictions += int(preds["degraded"].sum())
            self.features.extend(feats.to_dict("records"))

    def snapshot(self, include_drift: bool = False) -> dict:
        with self._lock:
            lat = np.array(self.latencies) if self.latencies else np.array([0.0])
            n, p = max(self.requests, 1), max(self.predictions, 1)
            snap = {
                "requests": self.requests,
                "latency_ms": {q: round(float(np.percentile(lat, v)), 2) for q, v in (("p50", 50), ("p95", 95), ("p99", 99))},
                "error_rate": round(self.errors_5xx / n, 5),
                "client_error_rate": round(self.errors_4xx / n, 5),
                "predictions": self.predictions,
                "fallback_rate": round(self.fallback_predictions / p, 5),
                "alert_rate": round(self.positives / p, 5),
            }
            window = list(self.features) if include_drift else []
        if self.validation_alert_rate and self.predictions >= MIN_ROWS_FOR_DRIFT:
            snap["alert_rate_ratio"] = round(snap["alert_rate"] / self.validation_alert_rate, 3)
        snap["system_alerts"] = monitoring.evaluate_system_alerts({
            "p95_latency_ms": snap["latency_ms"]["p95"], "error_rate": snap["error_rate"],
            "fallback_rate": snap["fallback_rate"], "alert_rate_ratio": snap.get("alert_rate_ratio")})
        if include_drift:
            if self.reference and len(window) >= MIN_ROWS_FOR_DRIFT:
                rep = monitoring.drift_report(self.reference, pd.DataFrame(window))
                snap["drift"] = {"window_rows": len(window), "features_in_alert": int((rep["status"] == "alert").sum()),
                                 "top": rep.head(5)[["feature", "psi", "status"]].round(4).to_dict(orient="records")}
            else:
                snap["drift"] = {"window_rows": len(window), "note": f"need >= {MIN_ROWS_FOR_DRIFT} scored rows"}
        return snap
