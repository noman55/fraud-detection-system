"""Model loading and scoring, decoupled from the web layer.

Degradation ladder (each step is exercised by tests):
  1. gradient-boosting model (normal path)
  2. validated risk-points rule baseline (model/preprocessor missing, scoring error, or circuit open)
  3. ServiceUnavailable -> HTTP 503 with a clear message (even the rule cannot score)
A circuit breaker skips the model for a cool-down after repeated failures so a broken model cannot add latency.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import engineer_features, rule_score

log = logging.getLogger("fraud.inference")

DEFAULT_RULE = {"amount_p95": 250.0, "threshold": 2.0}
OPTIONAL_FIELDS = ["customer_age", "account_age_days", "balance_before", "avg_amount_7d",
                   "txn_count_1h", "txn_count_24h", "minutes_since_last_txn", "is_new_device"]
RULE_MAX_POINTS = 5.0


class ServiceUnavailable(RuntimeError):
    pass


class Predictor:
    def __init__(self, artifact_dir: Path | str | None = None):
        self.dir = Path(artifact_dir or config.ARTIFACT_DIR)
        self.model = self.preprocessor = None
        self.metadata: dict = {}
        self.reference: dict | None = None
        self.model_version = "none"
        self.model_threshold = 1.01
        self._fail_count, self._open_until = 0, 0.0
        self._lock = threading.Lock()
        self._load()

    # ---- loading -------------------------------------------------------------------------------
    def _load(self) -> None:
        model_dir, pipe_dir = self.dir / "model", self.dir / "data_pipeline"
        try:
            self.metadata = json.loads((model_dir / "metadata.json").read_text())
            thr = self.metadata["models"]["gbm"]["threshold"]
            self.model_threshold = 1.01 if thr is None else float(thr)
        except Exception as exc:  # missing/corrupt metadata -> run on defaults
            log.warning("metadata unavailable: %s", type(exc).__name__)
        try:
            self.preprocessor = joblib.load(pipe_dir / "preprocessor.joblib")
            self.model = joblib.load(model_dir / "model.joblib")
            self.model_version = "gbm-" + hashlib.sha256((model_dir / "model.joblib").read_bytes()).hexdigest()[:8]
            self._cat_known = {
                col: set(cats) for col, cats in zip(
                    config.CATEGORICAL_FEATURES,
                    self.preprocessor.named_transformers_["cat"].named_steps["onehot"].categories_)}
            w = self.preprocessor.named_transformers_["num"].named_steps["winsorize"]
            self._bounds = {c: (lo, hi) for c, lo, hi in zip(config.NUMERIC_FEATURES, w.low_, w.high_)}
        except Exception as exc:
            self.model = self.preprocessor = None
            self._cat_known, self._bounds = {}, {}
            log.error("model artifacts failed to load (%s); serving rule fallback only", type(exc).__name__)
        try:
            self.reference = json.loads((pipe_dir / "reference_distribution.json").read_text())
        except Exception:
            self.reference = None

    @property
    def model_loaded(self) -> bool:
        return self.model is not None and self.preprocessor is not None

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._open_until

    @property
    def validation_alert_rate(self) -> float | None:
        try:
            return float(self.metadata["models"]["gbm"]["validation"]["alert_rate"])
        except Exception:
            return None

    def _record_failure(self) -> None:
        with self._lock:
            self._fail_count += 1
            if self._fail_count >= config.CIRCUIT_FAILURE_LIMIT:
                self._open_until = time.monotonic() + config.CIRCUIT_COOLDOWN_SECONDS
                self._fail_count = 0
                log.error("circuit opened for %ss", config.CIRCUIT_COOLDOWN_SECONDS)

    def _record_success(self) -> None:
        with self._lock:
            self._fail_count = 0

    # ---- scoring -------------------------------------------------------------------------------
    def _warnings(self, raw: pd.DataFrame, feats: pd.DataFrame) -> list[list[str]]:
        out: list[list[str]] = [[] for _ in range(len(raw))]
        for col in OPTIONAL_FIELDS:
            if col in raw:
                for i in np.flatnonzero(raw[col].isna().to_numpy()):
                    out[i].append(f"missing:{col}")
        for col, known in self._cat_known.items():
            for i in np.flatnonzero(~raw[col].isin(known).to_numpy()):
                out[i].append(f"unseen_category:{col}={raw[col].iloc[i]}")
        for col in ("amount", "amount_to_avg7d", "amount_to_balance", "txn_count_1h", "txn_count_24h"):
            if col in self._bounds:
                lo, hi = self._bounds[col]
                vals = feats[col].to_numpy(dtype=float)
                for i in np.flatnonzero((vals < lo) | (vals > hi)):
                    out[i].append(f"clipped_outlier:{col}")
        return out

    def predict_frame(self, raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (predictions, engineered features); features feed the live drift monitor."""
        feats = engineer_features(raw)
        warnings = self._warnings(raw, feats)
        scores, model_used = None, "rule_fallback"
        if self.model_loaded and not self.circuit_open:
            try:
                scores = self.model.predict_proba(self.preprocessor.transform(feats))[:, 1]
                model_used = "gbm"
                self._record_success()
            except Exception as exc:
                log.error("model scoring failed (%s); using rule fallback", type(exc).__name__)
                self._record_failure()
        if scores is None:
            rule = self.metadata.get("models", {}).get("rule", {})
            p95 = rule.get("amount_p95", DEFAULT_RULE["amount_p95"])
            rule_thr = rule.get("threshold") or DEFAULT_RULE["threshold"]
            try:
                points = rule_score(feats, p95)
            except Exception as exc:
                raise ServiceUnavailable("Scoring is temporarily unavailable") from exc
            scores, threshold = points / RULE_MAX_POINTS, rule_thr / RULE_MAX_POINTS
            decisions = points >= rule_thr
        else:
            threshold = self.model_threshold
            decisions = scores >= threshold
        degraded = model_used != "gbm"
        return pd.DataFrame({
            "fraud_score": np.round(scores, 6), "is_fraud": decisions, "decision_threshold": round(float(threshold), 6),
            "model_used": model_used, "degraded": degraded, "warnings": warnings,
            "model_version": self.model_version if not degraded else "rule-baseline",
        }, index=raw.index), feats
