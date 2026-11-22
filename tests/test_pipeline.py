"""Leakage, split integrity, preprocessing and data-generation tests."""
import hashlib

import numpy as np
import pandas as pd

from src import config, generate_data
from src.data_pipeline import load_data, temporal_split
from src.features import Winsorizer, build_preprocessor, engineer_features


def test_generation_is_deterministic():
    a = generate_data.generate(n_customers=100, n_days=20, seed=3)
    b = generate_data.generate(n_customers=100, n_days=20, seed=3)
    assert hashlib.md5(a.to_csv().encode()).hexdigest() == hashlib.md5(b.to_csv().encode()).hexdigest()


def test_fraud_rate_is_below_one_percent(small_df):
    assert 0.003 < small_df["is_fraud"].mean() < 0.01


def test_velocity_features_use_only_past_events(small_df):
    first = small_df.sort_values("timestamp").groupby("customer_id").head(1)
    assert (first["txn_count_1h"] == 0).all() and (first["txn_count_24h"] == 0).all()
    assert first["avg_amount_7d"].isna().all()  # no history -> no 7-day average


def test_split_is_strictly_chronological_and_disjoint(csv_path):
    s = temporal_split(load_data(csv_path))
    assert s["train"]["_ts"].max() < s["val"]["_ts"].min()
    assert s["val"]["_ts"].max() < s["test"]["_ts"].min()
    ids = [set(v[config.ID_COL]) for v in s.values()]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2]) and not (ids[0] & ids[2])
    assert sum(len(v) for v in s.values()) == len(load_data(csv_path))


def test_leakage_audit_passed(artifacts):
    import json
    audit = json.loads((artifacts[0] / "data_pipeline" / "leakage_audit.json").read_text())
    assert audit["all_passed"] and audit["velocity_features_causal_match_rate"] >= 0.99


def test_preprocessor_is_fitted_on_train_only(artifacts):
    _, prep = artifacts
    imputer = prep.preprocessor.named_transformers_["num"].named_steps["impute"]
    train_med = prep.features["train"][config.NUMERIC_FEATURES].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, train_med, equal_nan=True)
    scaler = prep.preprocessor.named_transformers_["num"].named_steps["scale"]
    train_only = build_preprocessor().fit(prep.features["train"])
    np.testing.assert_allclose(scaler.mean_, train_only.named_transformers_["num"].named_steps["scale"].mean_)


def test_transform_does_not_change_fitted_state(artifacts):
    _, prep = artifacts
    before = prep.preprocessor.named_transformers_["num"].named_steps["scale"].mean_.copy()
    prep.preprocessor.transform(prep.features["test"])
    np.testing.assert_array_equal(before, prep.preprocessor.named_transformers_["num"].named_steps["scale"].mean_)


def test_unseen_category_encodes_without_error(artifacts):
    _, prep = artifacts
    f = prep.features["val"].head(5).copy()
    f["merchant_category"] = "never_seen_before"
    out = prep.preprocessor.transform(f)
    assert out.shape[0] == 5 and np.isfinite(out).all()


def test_winsorizer_bounds_come_from_training_data():
    w = Winsorizer(0.0, 0.9).fit(np.arange(100, dtype=float).reshape(-1, 1))
    assert w.transform(np.array([[1000.0]]))[0, 0] <= 90.0


def test_engineered_features_handle_missing_inputs():
    raw = pd.DataFrame([{"timestamp": "2026-01-01T03:00:00Z", "home_country": "US", "country": "NG", "amount": 10.0,
                         "transaction_type": "purchase", "merchant_category": "retail", "channel": "pos",
                         "payment_method": "wallet"}])
    f = engineer_features(raw)
    assert f.loc[0, "is_foreign"] == 1.0 and f.loc[0, "is_night"] == 1.0
    assert np.isnan(f.loc[0, "avg_amount_7d"])  # left for the train-fitted imputer
    assert list(f.columns) == config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES
