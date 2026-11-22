"""Leakage-free data pipeline: load -> temporal split -> audit -> fit preprocessing on TRAIN only.

Run:  python -m src.data_pipeline
Outputs (artifacts/data_pipeline/): preprocessor.joblib, split_summary.json,
leakage_audit.json, reference_distribution.json
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import build_preprocessor, engineer_features


@dataclass
class Prepared:
    raw: dict[str, pd.DataFrame]       # split name -> raw rows (with label)
    features: dict[str, pd.DataFrame]  # split name -> engineered (pre-scaling) features
    y: dict[str, np.ndarray]
    preprocessor: object


def load_data(path=config.DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["_ts"] = pd.to_datetime(df[config.TIME_COL], utc=True)
    return df.sort_values("_ts", kind="stable").reset_index(drop=True)


def temporal_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Strict time-cutoff split. Boundaries are timestamps, so no two splits share an instant."""
    t = df["_ts"]
    cut_val = t.iloc[int(len(df) * config.TRAIN_FRAC)]
    cut_test = t.iloc[int(len(df) * (config.TRAIN_FRAC + config.VAL_FRAC))]
    return {
        "train": df[t < cut_val].copy(),
        "val": df[(t >= cut_val) & (t < cut_test)].copy(),
        "test": df[t >= cut_test].copy(),
    }


def _causal_recompute_match(df: pd.DataFrame, n_samples: int = 2000, seed: int = config.SEED) -> float:
    """Recompute txn_count_1h from strictly EARLIER same-customer events and compare to the stored feature."""
    ts = df["_ts"].astype("int64").to_numpy() // 10**9
    by_cust = {c: np.sort(ts[idx]) for c, idx in df.groupby("customer_id").indices.items()}
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(df), min(n_samples, len(df)), replace=False)
    cust = df["customer_id"].to_numpy()
    stored = df["txn_count_1h"].to_numpy()
    ok = 0
    for r in rows:
        past = by_cust[cust[r]]
        # earlier events within the last hour; ties at the same second are counted by stable order in the generator
        n_window = np.sum((past < ts[r]) & (past >= ts[r] - 3600))
        n_ties = np.sum(past == ts[r])  # tied events may or may not precede this one
        ok += int(n_window <= stored[r] <= n_window + n_ties)
    return ok / len(rows)


def audit_split(df: pd.DataFrame, splits: dict[str, pd.DataFrame], preprocessor, feats: dict[str, pd.DataFrame]) -> dict:
    tr, va, te = splits["train"], splits["val"], splits["test"]
    num_cols = config.NUMERIC_FEATURES
    imputer = preprocessor.named_transformers_["num"].named_steps["impute"]
    train_median = feats["train"][num_cols].median().to_numpy()
    full_median = engineer_features(df)[num_cols].median().to_numpy()
    fitted_on_train = bool(np.allclose(imputer.statistics_, train_median, equal_nan=True))
    differs_from_full = not np.allclose(imputer.statistics_, full_median, equal_nan=True)
    ids = [set(s[config.ID_COL]) for s in (tr, va, te)]
    checks = {
        "chronological_order": bool(tr["_ts"].max() < va["_ts"].min() and va["_ts"].max() < te["_ts"].min()),
        "no_transaction_id_overlap": not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]),
        "splits_cover_all_rows": len(tr) + len(va) + len(te) == len(df),
        "preprocessor_statistics_equal_train_only": fitted_on_train,
        "preprocessor_statistics_differ_from_full_data": differs_from_full,
        "velocity_features_causal_match_rate": round(_causal_recompute_match(df), 4),
    }
    checks["all_passed"] = bool(
        all(v for k, v in checks.items() if isinstance(v, bool)) and checks["velocity_features_causal_match_rate"] >= 0.99
    )
    return checks


def reference_distribution(train_features: pd.DataFrame) -> dict:
    """Training-time reference used by the drift monitor (PSI / KS / category shares)."""
    ref = {"numeric": {}, "categorical": {}}
    for col in config.NUMERIC_FEATURES:
        s = train_features[col].dropna().to_numpy()
        if len(np.unique(s)) <= 2:  # binary flag: monitor the positive rate
            ref["numeric"][col] = {"type": "binary", "rate": float(np.mean(s))}
            continue
        edges = np.unique(np.quantile(s, np.linspace(0, 1, 11)))
        counts, _ = np.histogram(np.clip(s, edges[0], edges[-1]), bins=edges)
        ref["numeric"][col] = {
            "type": "continuous", "edges": edges.tolist(), "proportions": (counts / counts.sum()).tolist(),
            "sample": np.random.default_rng(config.SEED).choice(s, min(5000, len(s)), replace=False).tolist(),
        }
    for col in config.CATEGORICAL_FEATURES:
        ref["categorical"][col] = train_features[col].fillna("missing").value_counts(normalize=True).to_dict()
    return ref


def run_data_pipeline(data_path=config.DATA_PATH, out_dir: Path | None = None) -> Prepared:
    out = Path(out_dir or config.ARTIFACT_DIR) / "data_pipeline"
    out.mkdir(parents=True, exist_ok=True)
    df = load_data(data_path)
    splits = temporal_split(df)
    feats = {k: engineer_features(v) for k, v in splits.items()}
    y = {k: v[config.TARGET].to_numpy() for k, v in splits.items()}

    preprocessor = build_preprocessor().fit(feats["train"])  # <- fit on TRAIN only
    audit = audit_split(df, splits, preprocessor, feats)

    summary = {
        k: {
            "rows": int(len(v)), "fraud_count": int(y[k].sum()), "fraud_rate": float(y[k].mean()),
            "start": v["_ts"].min().isoformat(), "end": v["_ts"].max().isoformat(),
        } for k, v in splits.items()
    }
    summary["total_rows"] = int(len(df))
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    (out / "reference_distribution.json").write_text(json.dumps(reference_distribution(feats["train"])))
    print(json.dumps(summary, indent=2))
    print("Leakage audit:", json.dumps(audit, indent=2))
    if not audit["all_passed"]:
        raise RuntimeError("Leakage audit failed")
    return Prepared(splits, feats, y, preprocessor)


def load_prepared(data_path=config.DATA_PATH, artifact_dir: Path | None = None) -> Prepared:
    """Rebuild splits deterministically and load the already-fitted preprocessor from artifacts."""
    art = Path(artifact_dir or config.ARTIFACT_DIR) / "data_pipeline"
    splits = temporal_split(load_data(data_path))
    feats = {k: engineer_features(v) for k, v in splits.items()}
    y = {k: v[config.TARGET].to_numpy() for k, v in splits.items()}
    return Prepared(splits, feats, y, joblib.load(art / "preprocessor.joblib"))


if __name__ == "__main__":
    run_data_pipeline()
