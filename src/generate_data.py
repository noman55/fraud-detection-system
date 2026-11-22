"""Synthetic card-transaction generator (Option B: fraud detection, <1% fraud).

Design goals
* Realistic, imperfectly separable fraud so the metrics are meaningful (no trivial 100% AUC).
* Fraud arrives as short *bursts* on compromised accounts; velocity features then emerge
  naturally and are computed strictly from PAST events (no look-ahead leakage).
* Hard negatives: legitimate travel, new devices, large purchases and shopping sprees.
* ~25% of fraud bursts are "stealthy" (domestic, known device, normal amounts).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src import config

COUNTRIES = ["US", "GB", "IN", "DE", "CA", "AU", "FR", "SG", "BR", "NG", "RU"]
HOME_P = np.array([0.50, 0.12, 0.10, 0.08, 0.07, 0.05, 0.04, 0.04])
HOME_COUNTRIES = COUNTRIES[:8]
CATEGORIES = ["grocery", "retail", "restaurants", "utilities", "travel", "entertainment",
              "electronics", "health", "fuel", "gift_cards", "jewelry", "crypto_exchange", "online_services"]
CAT_P = np.array([0.22, 0.19, 0.14, 0.08, 0.05, 0.08, 0.06, 0.07, 0.06, 0.02, 0.01, 0.005, 0.015])
CAT_P = CAT_P / CAT_P.sum()
CAT_MULT = dict(zip(CATEGORIES, [1.5, 1.2, 1.0, 2.0, 6.0, 1.0, 5.0, 1.8, 1.4, 3.0, 8.0, 6.0, 1.5]))
FRAUD_CATS = ["electronics", "gift_cards", "jewelry", "travel", "crypto_exchange", "retail", "online_services"]
FRAUD_CAT_P = np.array([0.30, 0.20, 0.10, 0.15, 0.10, 0.10, 0.05])
HOUR_W = np.array([0.5, 0.3, 0.2, 0.2, 0.3, 0.6, 1.2, 2, 3, 3.5, 4, 4.5, 5, 4.5, 4, 4, 4.5, 5, 5, 4.5, 3.5, 2.5, 1.5, 0.8])
HOUR_W = HOUR_W / HOUR_W.sum()


def _legit(rng, cust, n_days, t0):
    n_per = rng.poisson(cust["rate"] * n_days)
    idx = np.repeat(np.arange(len(cust["rate"])), n_per)
    n = len(idx)
    day = rng.integers(0, n_days, n)
    hour = rng.choice(24, n, p=HOUR_W)
    ts = t0 + day * 86400 + hour * 3600 + rng.integers(0, 3600, n)

    cat = rng.choice(CATEGORIES, n, p=CAT_P)
    mult = np.array([CAT_MULT[c] for c in cat])
    amount = np.exp(cust["mu"][idx] + np.log(mult) + rng.normal(0, 0.7, n))
    home = cust["home"][idx]
    foreign = rng.random(n) < 0.035
    country = np.where(foreign, rng.choice(COUNTRIES, n), home)
    df = pd.DataFrame({
        "cust": idx, "ts": ts.astype(float), "amount": amount, "merchant_category": cat,
        "transaction_type": rng.choice(["purchase", "payment", "transfer", "withdrawal"], n, p=[0.66, 0.20, 0.08, 0.06]),
        "channel": rng.choice(["mobile", "desktop", "pos", "tablet", "atm"], n, p=[0.42, 0.20, 0.30, 0.05, 0.03]),
        "payment_method": rng.choice(["credit_card", "debit_card", "wallet", "bank_transfer"], n, p=[0.40, 0.35, 0.15, 0.10]),
        "country": country, "is_new_device": (rng.random(n) < 0.04).astype(float), "is_fraud": 0,
    })
    # Shopping sprees: legitimate quick follow-up purchases (source of velocity false positives)
    seeds = df.sample(frac=0.012, random_state=int(rng.integers(1_000_000)))
    extra = []
    for k in range(1, 4):
        part = seeds.sample(frac=1.0 / k, random_state=k).copy()
        part["ts"] = part["ts"] + rng.exponential(360, len(part)) * k
        part["amount"] = np.exp(cust["mu"][part["cust"].to_numpy()] + rng.normal(0.3, 0.7, len(part)))
        extra.append(part)
    return pd.concat([df] + extra, ignore_index=True)


def _fraud(rng, cust, n_frauds, n_days, t0):
    sizes = []
    while sum(sizes) < n_frauds:
        sizes.append(int(rng.choice([1, 2, 3, 4, 5, 6], p=[0.30, 0.25, 0.20, 0.12, 0.08, 0.05])))
    sizes[-1] -= sum(sizes) - n_frauds
    sizes = [s for s in sizes if s > 0]
    nb = len(sizes)
    victim = rng.integers(0, len(cust["rate"]), nb)
    stealth = rng.random(nb) < 0.25
    night = rng.random(nb) < 0.45
    hour = np.where(night, rng.integers(0, 6, nb), rng.integers(6, 24, nb))
    start = t0 + rng.integers(0, n_days, nb) * 86400 + hour * 3600 + rng.integers(0, 3600, nb)
    foreign_country = rng.choice([c for c in COUNTRIES if c not in ("US",)], nb)
    foreign = (rng.random(nb) < 0.75) & ~stealth
    new_dev = (rng.random(nb) < 0.85) & ~stealth

    rows = []
    for b in range(nb):
        k = sizes[b]
        gaps = np.cumsum(np.r_[0.0, rng.exponential(480, k - 1)])
        if stealth[b]:
            cat = rng.choice(CATEGORIES, k, p=CAT_P)
            amount = np.exp(cust["mu"][victim[b]] + np.log([CAT_MULT[c] for c in cat]) + rng.normal(0.35, 0.6, k))
            channel = rng.choice(["mobile", "desktop", "pos"], k, p=[0.4, 0.3, 0.3])
            ttype = rng.choice(["purchase", "payment"], k, p=[0.85, 0.15])
        else:
            cat = rng.choice(FRAUD_CATS, k, p=FRAUD_CAT_P)
            amount = np.exp(cust["mu"][victim[b]] + rng.normal(1.6, 0.7, k) + 0.25 * np.log([CAT_MULT[c] for c in cat]))
            channel = rng.choice(["desktop", "mobile", "tablet"], k, p=[0.5, 0.45, 0.05])
            ttype = rng.choice(["purchase", "transfer", "withdrawal"], k, p=[0.70, 0.20, 0.10])
        rows.append(pd.DataFrame({
            "cust": victim[b], "ts": start[b] + gaps, "amount": amount, "merchant_category": cat,
            "transaction_type": ttype, "channel": channel,
            "payment_method": rng.choice(["credit_card", "wallet", "debit_card"], k, p=[0.6, 0.25, 0.15]),
            "country": foreign_country[b] if foreign[b] else cust["home"][victim[b]],
            "is_new_device": float(new_dev[b]), "is_fraud": 1,
        }))
    return pd.concat(rows, ignore_index=True)


def _causal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Velocity features from strictly earlier events of the same customer."""
    df = df.sort_values(["cust", "ts"], kind="stable").reset_index(drop=True)
    n = len(df)
    c1, c24 = np.zeros(n), np.zeros(n)
    avg7, since = np.full(n, np.nan), np.full(n, 10080.0)
    bounds = np.r_[0, np.flatnonzero(np.diff(df["cust"].to_numpy())) + 1, n]
    ts, amt = df["ts"].to_numpy(), df["amount"].to_numpy()
    for a, b in zip(bounds[:-1], bounds[1:]):
        t, i = ts[a:b], np.arange(b - a)
        c1[a:b] = i - np.searchsorted(t, t - 3600, "left")
        c24[a:b] = i - np.searchsorted(t, t - 86400, "left")
        j7 = np.searchsorted(t, t - 7 * 86400, "left")
        cum = np.r_[0.0, np.cumsum(amt[a:b])]
        cnt = i - j7
        with np.errstate(invalid="ignore", divide="ignore"):
            avg7[a:b] = np.where(cnt > 0, (cum[i] - cum[j7]) / np.maximum(cnt, 1), np.nan)
        if b - a > 1:
            since[a + 1:b] = np.minimum(np.diff(t) / 60.0, 10080.0)
    df["txn_count_1h"], df["txn_count_24h"] = c1, c24
    df["avg_amount_7d"], df["minutes_since_last_txn"] = avg7, since
    return df


def generate(n_customers=config.N_CUSTOMERS, n_days=config.N_DAYS, seed=config.SEED,
             fraud_rate=config.TARGET_FRAUD_RATE, start=config.START_DATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(start, tz="UTC").timestamp()
    cust = {
        "rate": rng.gamma(2.0, 0.275, n_customers),
        "mu": rng.normal(3.5, 0.45, n_customers),
        "home": rng.choice(HOME_COUNTRIES, n_customers, p=HOME_P / HOME_P.sum()),
        "age": np.clip(rng.normal(40, 13, n_customers), 18, 85).round(),
        "acct_age": np.clip(rng.exponential(700, n_customers) + 30, 30, 3650),
        "balance": np.exp(rng.normal(7.8, 0.9, n_customers)),
    }
    legit = _legit(rng, cust, n_days, t0)
    n_frauds = int(round(fraud_rate * len(legit) / (1 - fraud_rate)))
    df = pd.concat([legit, _fraud(rng, cust, n_frauds, n_days, t0)], ignore_index=True)
    df["amount"] = df["amount"].clip(0.5, 20000).round(2)
    df["ts"] = np.floor(df["ts"])  # whole seconds, so the leakage audit can recompute features exactly
    df = _causal_features(df)

    c = df["cust"].to_numpy()
    bal = cust["balance"][c] * np.exp(rng.normal(0, 0.3, len(df)))
    df["balance_before"] = np.where(bal < df["amount"], df["amount"] * rng.uniform(1.0, 1.6, len(df)), bal).round(2)
    df["customer_age"] = cust["age"][c]
    df["account_age_days"] = cust["acct_age"][c].round()  # kept stationary so PSI does not flag benign ageing
    df["home_country"] = cust["home"][c]
    df["customer_id"] = [f"cust_{x:05d}" for x in c]
    df["avg_amount_7d"] = df["avg_amount_7d"].round(2)
    df["minutes_since_last_txn"] = df["minutes_since_last_txn"].round(1)

    # Small rate of feed gaps so imputation paths are exercised
    for col in ("customer_age", "balance_before", "is_new_device"):
        df.loc[rng.random(len(df)) < 0.01, col] = np.nan

    df = df.sort_values("ts", kind="stable").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["ts"], unit="s", utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["transaction_id"] = [f"txn_{i:07d}" for i in range(len(df))]
    cols = ["transaction_id", "timestamp", "customer_id", "amount", "transaction_type", "merchant_category",
            "channel", "payment_method", "country", "home_country", "customer_age", "account_age_days",
            "balance_before", "avg_amount_7d", "txn_count_1h", "txn_count_24h", "minutes_since_last_txn",
            "is_new_device", "is_fraud"]
    return df[cols]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(config.DATA_PATH))
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()
    df = generate(seed=args.seed)
    config.DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    # Small committed sample for the batch-CLI quickstart (last 200 rows, label dropped)
    df.tail(200).drop(columns="is_fraud").to_csv(config.SAMPLE_PATH, index=False)
    print(f"Wrote {len(df):,} rows to {args.out} | fraud rate {df['is_fraud'].mean():.3%} | "
          f"{df['timestamp'].min()} -> {df['timestamp'].max()}")


if __name__ == "__main__":
    main()
