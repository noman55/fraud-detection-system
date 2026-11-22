"""API contract, validation, fallback, auth and batch-CLI tests (in-process; no live server)."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving import predict_batch
from serving.app import create_app
from src import config


def test_health_reports_ok_with_artifacts(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] and body["preprocessor_loaded"] and not body["circuit_open"]


def test_predict_returns_scored_response(client, tx):
    r = client.post("/predict", json=tx)
    assert r.status_code == 200
    b = r.json()
    assert b["transaction_id"] == tx["transaction_id"] and 0 <= b["fraud_score"] <= 1
    assert b["model_used"] == "gbm" and b["degraded"] is False
    assert b["is_fraud"] == (b["fraud_score"] >= b["decision_threshold"])
    assert "X-Process-Time-Ms".lower() in r.headers


def test_high_risk_pattern_scores_above_benign_pattern(client, tx):
    benign = {**tx, "amount": 12.0, "country": "US", "is_new_device": False, "txn_count_1h": 0, "txn_count_24h": 1,
              "merchant_category": "grocery", "channel": "pos", "timestamp": "2026-10-28T14:00:00Z",
              "minutes_since_last_txn": 3000.0}
    assert client.post("/predict", json=tx).json()["fraud_score"] > client.post("/predict", json=benign).json()["fraud_score"]


@pytest.mark.parametrize("patch", [
    {"amount": -1}, {"amount": 0}, {"amount": 2_000_000}, {"amount": "abc"}, {"country": "usa"},
    {"transaction_type": "barter"}, {"customer_age": 5}, {"txn_count_1h": 9, "txn_count_24h": 2},
    {"transaction_id": "a b;c"}, {"timestamp": "not-a-date"}, {"unknown_field": 1},
])
def test_invalid_payloads_rejected_with_422(client, tx, patch):
    r = client.post("/predict", json={**tx, **patch})
    assert r.status_code == 422
    body = r.json()
    assert body["error"] == "validation_error" and body["details"]
    assert set(body["details"][0]) == {"field", "message"}  # submitted values are never echoed back


def test_missing_required_field_and_bad_json(client, tx):
    del tx["country"]
    assert client.post("/predict", json=tx).status_code == 422
    assert client.post("/predict", content=b"{bad", headers={"content-type": "application/json"}).status_code == 422


def test_missing_optionals_and_unseen_category_are_scored_with_warnings(client, tx):
    r = client.post("/predict", json={**tx, "avg_amount_7d": None, "merchant_category": "never_seen"})
    assert r.status_code == 200
    w = r.json()["warnings"]
    assert "missing:avg_amount_7d" in w and any(x.startswith("unseen_category:merchant_category") for x in w)


def test_extreme_value_is_clipped_not_crashing(client, tx):
    r = client.post("/predict", json={**tx, "amount": 1_000_000.0, "balance_before": 9_000_000.0})
    assert r.status_code == 200 and any("clipped_outlier" in w for w in r.json()["warnings"])


def test_batch_preserves_order_and_ids(client, tx):
    txs = [{**tx, "transaction_id": f"b{i}", "amount": 10.0 + i} for i in range(25)]
    r = client.post("/predict/batch", json={"transactions": txs})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 25 and [p["transaction_id"] for p in body["predictions"]] == [t["transaction_id"] for t in txs]


def test_batch_limits(client, tx):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    assert client.post("/predict/batch", json={"transactions": [tx] * (config.MAX_BATCH_SIZE + 1)}).status_code == 422


def test_batch_matches_single_scoring(client, tx):
    single = client.post("/predict", json=tx).json()["fraud_score"]
    batch = client.post("/predict/batch", json={"transactions": [tx, tx]}).json()["predictions"]
    assert batch[0]["fraud_score"] == pytest.approx(single) == pytest.approx(batch[1]["fraud_score"])


def test_model_failure_falls_back_to_rules(artifacts, tx):
    app = create_app(artifacts[0])
    c = TestClient(app, raise_server_exceptions=False)

    class Broken:
        def predict_proba(self, X):
            raise RuntimeError("boom")

    app.state.predictor.model = Broken()
    r = c.post("/predict", json=tx)
    assert r.status_code == 200
    b = r.json()
    assert b["model_used"] == "rule_fallback" and b["degraded"] is True and b["model_version"] == "rule-baseline"


def test_circuit_breaker_opens_after_repeated_failures(artifacts, tx):
    app = create_app(artifacts[0])
    c = TestClient(app, raise_server_exceptions=False)

    class Broken:
        calls = 0

        def predict_proba(self, X):
            Broken.calls += 1
            raise RuntimeError("boom")

    app.state.predictor.model = Broken()
    for _ in range(config.CIRCUIT_FAILURE_LIMIT + 3):
        assert c.post("/predict", json=tx).status_code == 200
    assert Broken.calls == config.CIRCUIT_FAILURE_LIMIT  # later requests skip the broken model entirely
    h = c.get("/health").json()
    assert h["circuit_open"] and h["status"] == "degraded"


def test_missing_artifacts_serve_rule_fallback(tmp_path, tx):
    c = TestClient(create_app(tmp_path), raise_server_exceptions=False)
    assert c.get("/health").json()["status"] == "degraded"
    r = c.post("/predict", json=tx)
    assert r.status_code == 200 and r.json()["model_used"] == "rule_fallback"


def test_unhandled_error_returns_generic_500_without_internals(artifacts, tx, monkeypatch):
    app = create_app(artifacts[0])
    c = TestClient(app, raise_server_exceptions=False)
    monkeypatch.setattr(app.state.predictor, "predict_frame", lambda raw: 1 / 0)
    r = c.post("/predict", json=tx)
    assert r.status_code == 500 and r.json() == {"error": "internal_error"}


def test_api_key_required_when_configured(artifacts, tx, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "s3cret")
    c = TestClient(create_app(artifacts[0]), raise_server_exceptions=False)
    assert c.get("/health").status_code == 200  # liveness stays open
    assert c.post("/predict", json=tx).status_code == 401
    assert c.post("/predict", json=tx, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/predict", json=tx, headers={"X-API-Key": "s3cret"}).status_code == 200


def test_metrics_endpoint_tracks_requests_and_errors(client, tx):
    client.post("/predict", json=tx)
    client.post("/predict", json={**tx, "amount": -1})
    m = client.get("/metrics").json()
    assert m["requests"] >= 2 and m["client_error_rate"] > 0 and {"p50", "p95", "p99"} <= set(m["latency_ms"])


def test_batch_cli_scores_valid_rows_and_rejects_invalid(artifacts, small_df, tmp_path):
    df = small_df.drop(columns="is_fraud").tail(60).copy()
    df.loc[df.index[0], "amount"] = -5  # one bad row
    inp, out = tmp_path / "in.csv", tmp_path / "out.csv"
    df.to_csv(inp, index=False)
    summary = predict_batch.run(inp, out, artifacts[0])
    assert summary["scored_rows"] == 59 and summary["rejected_rows"] == 1
    preds = pd.read_csv(out)
    assert set(preds["transaction_id"]) == set(df["transaction_id"]) - {df["transaction_id"].iloc[0]}
    assert pd.read_csv(out.with_suffix(".rejects.csv")).loc[0, "transaction_id"] == df["transaction_id"].iloc[0]


def test_batch_cli_exits_2_on_missing_columns(artifacts, tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"transaction_id": ["a"]}).to_csv(bad, index=False)
    with pytest.raises(SystemExit) as e:
        predict_batch.run(bad, tmp_path / "o.csv", artifacts[0])
    assert e.value.code == 2
