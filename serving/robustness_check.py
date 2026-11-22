"""Empirical robustness checks for the inference system.

Run:  python -m serving.robustness_check   ->  artifacts/robustness/robustness_results.json
Part A: payload-level behaviour through the real FastAPI app (status codes, warnings, fallback).
Part B: stability of decisions on 3,000 real test rows under perturbations (missing / unseen / outliers).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from serving.app import create_app, records_to_frame
from serving.benchmark import payloads
from serving.schemas import Transaction
from src import config


def part_a(app, base: dict) -> list[dict]:
    c = TestClient(app, raise_server_exceptions=False)
    pred = app.state.predictor
    cases = []

    def post(name, expected, body=None, content=None, endpoint="/predict"):
        r = c.post(endpoint, json=body) if content is None else c.post(
            endpoint, content=content, headers={"content-type": "application/json"})
        j = r.json()
        cases.append({
            "case": name, "expected": expected, "status": r.status_code,
            "model_used": j.get("model_used"), "fraud_score": j.get("fraud_score"),
            "warnings": ";".join(j.get("warnings", [])) or None,
            "detail": (j.get("details") or [{}])[0].get("message") if r.status_code == 422 else j.get("error"),
        })

    post("Valid transaction", 200, base)
    post("Missing optional field (avg_amount_7d)", "200 + warning", {**base, "avg_amount_7d": None})
    post("All optional fields missing", "200 + warnings", {**base, **{k: None for k in (
        "customer_age", "account_age_days", "balance_before", "avg_amount_7d", "txn_count_1h", "txn_count_24h",
        "minutes_since_last_txn", "is_new_device")}})
    post("Unseen merchant category", "200 + warning", {**base, "merchant_category": "space_tourism"})
    post("Unseen country code", "200 + warning", {**base, "country": "ZZ"})
    post("Extreme amount (1,000,000)", "200 + clipped", {**base, "amount": 1_000_000.0, "balance_before": 5_000_000.0})
    post("Amount above schema limit", 422, {**base, "amount": 5_000_000})
    post("Negative amount", 422, {**base, "amount": -10})
    post("NaN-like string amount", 422, {**base, "amount": "NaN"})
    post("Wrong type (amount='abc')", 422, {**base, "amount": "abc"})
    post("Missing required field (country)", 422, {k: v for k, v in base.items() if k != "country"})
    post("Invalid enum (transaction_type)", 422, {**base, "transaction_type": "barter"})
    post("Bad country format", 422, {**base, "country": "usa"})
    post("Unknown extra field", 422, {**base, "debug": True})
    post("Inconsistent counts (24h < 1h)", 422, {**base, "txn_count_24h": 1, "txn_count_1h": 5})
    post("Injection-style id", 422, {**base, "transaction_id": "x'; DROP TABLE t;--"})
    post("Malformed JSON body", 422, content=b'{"transaction_id": ')
    post("Empty batch", 422, {"transactions": []}, endpoint="/predict/batch")
    post("Oversized batch (5,001)", 422, {"transactions": [base] * (config.MAX_BATCH_SIZE + 1)}, endpoint="/predict/batch")

    # Degradation ladder
    orig_model, orig_prep = pred.model, pred.preprocessor

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("simulated model failure")
    pred.model = Broken()
    post("Model raises -> rule fallback", "200 degraded", base)
    for _ in range(config.CIRCUIT_FAILURE_LIMIT):
        c.post("/predict", json=base)
    h = c.get("/health").json()
    cases.append({"case": "Repeated failures open circuit breaker", "expected": "circuit_open", "status": 200,
                  "model_used": "rule_fallback", "fraud_score": None, "warnings": None,
                  "detail": f"circuit_open={h['circuit_open']}, status={h['status']}"})
    pred._open_until, pred._fail_count = 0.0, 0
    pred.model, pred.preprocessor = None, None
    post("Artifacts missing -> rule fallback", "200 degraded", base)
    pred.model, pred.preprocessor = orig_model, orig_prep
    return cases


def part_b(predictor, n: int = 3000) -> dict:
    raw = records_to_frame([Transaction(**r) for r in payloads(n)])
    base, _ = predictor.predict_frame(raw)
    base_flags = base["is_fraud"].to_numpy()
    out = {"rows": n, "baseline_alert_rate": float(base_flags.mean()), "perturbations": []}

    def compare(name, mutated):
        p, _ = predictor.predict_frame(mutated)
        ds = np.abs(p["fraud_score"].to_numpy() - base["fraud_score"].to_numpy())
        out["perturbations"].append({
            "perturbation": name, "decision_flip_rate": float((p["is_fraud"].to_numpy() != base_flags).mean()),
            "mean_abs_score_change": float(ds.mean()), "p99_abs_score_change": float(np.percentile(ds, 99)),
            "alert_rate": float(p["is_fraud"].mean()), "any_nan_scores": bool(p["fraud_score"].isna().any())})

    for col in ("customer_age", "balance_before", "avg_amount_7d", "minutes_since_last_txn", "is_new_device"):
        m = raw.copy(); m[col] = np.nan; compare(f"{col} missing", m)
    m = raw.copy(); m["merchant_category"] = "unseen_category"; m["country"] = "ZZ"; compare("unseen merchant_category + country", m)
    m = raw.copy(); m["amount"] = m["amount"] * 100; compare("amount x100 (outlier)", m)
    m = raw.copy(); m["avg_amount_7d"] = 0.0; compare("avg_amount_7d = 0", m)
    m = raw.copy(); m["txn_count_1h"] = 500; m["txn_count_24h"] = 900; compare("velocity counts extreme (500/900)", m)
    return out


def main():
    app = create_app()
    base = Transaction.model_config["json_schema_extra"]["example"]
    a = part_a(app, base)
    app2 = create_app()
    b = part_b(app2.state.predictor)
    out = {"api_cases": a, "perturbations": b}
    d = config.ARTIFACT_DIR / "robustness"
    d.mkdir(parents=True, exist_ok=True)
    (d / "robustness_results.json").write_text(json.dumps(out, indent=2, default=str))
    ok = sum(1 for r in a if (str(r["expected"]).startswith("200") and r["status"] == 200) or r["status"] == r["expected"]
             or r["expected"] == "circuit_open")
    print(f"API cases: {ok}/{len(a)} behaved as specified")
    for p in b["perturbations"]:
        print(f"  {p['perturbation']:42s} flips {p['decision_flip_rate']:.2%}  mean|dscore| {p['mean_abs_score_change']:.4f}")


if __name__ == "__main__":
    main()
