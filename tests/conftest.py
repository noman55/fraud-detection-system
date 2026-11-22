"""Shared fixtures: a tiny end-to-end artifact set built in a temp dir (no live server needed)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from src import generate_data
from src.data_pipeline import run_data_pipeline
from src.train import train_models

BASE_TX = {
    "transaction_id": "txn_test_001", "timestamp": "2026-10-28T02:14:00Z", "customer_id": "cust_00042",
    "amount": 640.0, "transaction_type": "purchase", "merchant_category": "electronics", "channel": "desktop",
    "payment_method": "credit_card", "country": "NG", "home_country": "US", "customer_age": 41,
    "account_age_days": 820, "balance_before": 2400.0, "avg_amount_7d": 58.2, "txn_count_1h": 3,
    "txn_count_24h": 4, "minutes_since_last_txn": 6.5, "is_new_device": True,
}


@pytest.fixture(scope="session")
def small_df():
    return generate_data.generate(n_customers=500, n_days=45, seed=7)


@pytest.fixture(scope="session")
def csv_path(tmp_path_factory, small_df):
    p = tmp_path_factory.mktemp("data") / "tx.csv"
    small_df.to_csv(p, index=False)
    return p


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory, csv_path):
    out = tmp_path_factory.mktemp("artifacts")
    prep = run_data_pipeline(csv_path, out)
    train_models(prep, out, n_trials=2)
    return out, prep


@pytest.fixture()
def tx():
    return dict(BASE_TX)


@pytest.fixture()
def client(artifacts):
    app = create_app(artifacts[0])
    return TestClient(app, raise_server_exceptions=False)
