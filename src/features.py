"""Feature engineering and the fitted preprocessing pipeline.

This module is imported by BOTH training and serving so the exact same code path
produces features in both places (no training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RAW_NUMERIC = [
    "amount", "customer_age", "account_age_days", "balance_before", "avg_amount_7d",
    "txn_count_1h", "txn_count_24h", "minutes_since_last_txn", "is_new_device",
]
RAW_CATEGORICAL = ["transaction_type", "merchant_category", "channel", "payment_method", "country"]
RAW_COLUMNS = ["timestamp", "home_country"] + RAW_NUMERIC + RAW_CATEGORICAL


def engineer_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive model features from raw transaction fields. Missing inputs stay NaN
    (imputed later by the *train-fitted* preprocessor)."""
    df = pd.DataFrame(index=raw.index)
    for col in RAW_NUMERIC:
        df[col] = pd.to_numeric(raw[col], errors="coerce") if col in raw else np.nan
    for col in RAW_CATEGORICAL:
        df[col] = raw[col].astype("object") if col in raw else np.nan

    ts = pd.to_datetime(raw["timestamp"], utc=True, errors="coerce")
    df["hour"] = ts.dt.hour.astype(float)
    df["is_night"] = ((df["hour"] < 6)).astype(float).where(df["hour"].notna())
    df["log_amount"] = np.log1p(df["amount"].clip(lower=0))
    df["amount_to_avg7d"] = df["amount"] / (df["avg_amount_7d"] + 1.0)
    df["amount_to_balance"] = df["amount"] / (df["balance_before"].clip(lower=0) + 1.0)
    home = raw["home_country"] if "home_country" in raw else pd.Series(np.nan, index=raw.index)
    df["is_foreign"] = (raw["country"] != home).astype(float).where(home.notna() & raw["country"].notna())
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to quantile bounds learned on the TRAINING data only."""

    def __init__(self, lower: float = 0.001, upper: float = 0.999):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessor: impute -> winsorise -> scale (numeric); impute -> one-hot (categorical).
    Unseen categories encode to all-zeros instead of raising."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("winsorize", Winsorizer()),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)],
        sparse_threshold=0.0,
    )


def rule_score(features: pd.DataFrame, amount_p95: float) -> np.ndarray:
    """Interpretable risk-points baseline (0-5). Also the serving fallback when the model is unavailable."""
    f = features
    points = (
        (f["amount"].fillna(0) > amount_p95).astype(int)
        + (f["is_foreign"].fillna(0) > 0).astype(int)
        + (f["is_new_device"].fillna(0) > 0).astype(int)
        + (f["is_night"].fillna(0) > 0).astype(int)
        + (f["txn_count_1h"].fillna(0) >= 3).astype(int)
    )
    return points.to_numpy(dtype=float)
