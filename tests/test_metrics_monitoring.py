"""Metric, threshold-selection and drift-monitor unit tests."""
import numpy as np
import pandas as pd
import pytest

from src import monitoring
from src.metrics import best_threshold_by_net_benefit, compute_metrics, recall_at_precision


def test_best_threshold_maximises_net_benefit():
    y = np.array([1, 1, 0, 0, 0, 1])
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    amount = np.array([100, 100, 100, 100, 100, 5.0])  # the last fraud is cheaper than its review cost
    thr, nb = best_threshold_by_net_benefit(y, score, amount, review_cost=10)
    assert thr == pytest.approx(0.8)  # alert on the two top scores: 200 - 20
    assert nb == pytest.approx(180.0)


def test_threshold_is_infinite_when_alerting_never_pays():
    thr, nb = best_threshold_by_net_benefit(np.array([1, 0, 0]), np.array([0.9, 0.5, 0.1]), np.array([1.0, 1, 1]), 50)
    assert thr == float("inf") and nb == 0.0


def test_compute_metrics_confusion_and_cost():
    y, s, a = np.array([1, 1, 0, 0]), np.array([0.9, 0.2, 0.8, 0.1]), np.array([50.0, 70, 5, 5])
    m = compute_metrics(y, s, a, 0.5, review_cost=5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["fraud_amount_prevented"] == 50 and m["fraud_amount_missed"] == 70
    assert m["net_benefit"] == 50 - 5 * 2


def test_recall_at_precision_perfect_ranker():
    y = np.array([1, 1, 0, 0])
    assert recall_at_precision(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.99) == 1.0


def test_psi_zero_for_identical_and_large_for_shift():
    p = np.array([0.1] * 10)
    assert monitoring.psi(p, p) == pytest.approx(0.0, abs=1e-9)
    assert monitoring.psi(p, np.r_[np.full(5, 0.01), np.full(5, 0.19)]) > monitoring.PSI_ALERT


def test_psi_status_bands():
    assert [monitoring.status_from_psi(v) for v in (0.05, 0.15, 0.4)] == ["stable", "warn", "alert"]


def test_drift_report_flags_shift_but_not_stable_data(artifacts):
    import json
    out, prep = artifacts
    ref = json.loads((out / "data_pipeline" / "reference_distribution.json").read_text())
    stable = monitoring.drift_report(ref, prep.features["train"].sample(3000, random_state=1))
    assert (stable["status"] == "alert").sum() == 0
    shifted = monitoring.drift_report(ref, monitoring.simulate_covariate_shift(prep.features["train"].sample(3000, random_state=1)))
    assert (shifted["status"] == "alert").sum() >= 2


def test_categorical_psi_detects_new_dominant_category():
    ref = {"a": 0.5, "b": 0.5}
    assert monitoring.psi_categorical(ref, pd.Series(["c"] * 90 + ["a"] * 10)) > monitoring.PSI_ALERT


def test_system_alert_rules_and_concept_status():
    alerts = monitoring.evaluate_system_alerts({"p95_latency_ms": 300, "error_rate": 0.0, "fallback_rate": 0.02})
    assert {(a["metric"], a["level"]) for a in alerts} == {("p95_latency_ms", "critical"), ("fallback_rate", "warn")}
    assert monitoring.concept_drift_status(0.8, 0.79) == "ok"
    assert monitoring.concept_drift_status(0.8, 0.70) == "warn"
    assert monitoring.concept_drift_status(0.8, 0.5) == "critical"
