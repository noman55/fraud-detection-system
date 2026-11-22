"""Drift and health monitoring: PSI, KS test, category-share PSI, alert rules and a runnable demo.

Run:  python -m src.monitoring     # writes artifacts/monitoring/drift_demo.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

from src import config
from src.data_pipeline import load_prepared

EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_P_ALERT = 1e-3

# Thresholds used in the report's monitoring blueprint; evaluated by `evaluate_system_alerts`.
SYSTEM_RULES = {
    "p95_latency_ms": {"warn": 100, "critical": 250},
    "error_rate": {"warn": 0.01, "critical": 0.05},
    "fallback_rate": {"warn": 0.01, "critical": 0.10},
    "alert_rate_ratio": {"warn": 1.5, "critical": 2.5},  # live positive rate / validation positive rate
}
CONCEPT_RULES = {"pr_auc_relative_drop_warn": 0.10, "pr_auc_relative_drop_critical": 0.20}


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e, a = np.clip(np.asarray(expected, float), EPS, None), np.clip(np.asarray(actual, float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def psi_continuous(ref: dict, values: np.ndarray) -> float:
    edges = np.asarray(ref["edges"])
    v = np.asarray(values, float)
    v = np.clip(v[~np.isnan(v)], edges[0], edges[-1])
    counts, _ = np.histogram(v, bins=edges)
    return psi(ref["proportions"], counts / max(counts.sum(), 1))


def psi_binary(ref: dict, values: np.ndarray) -> float:
    v = np.asarray(values, float)
    rate = float(np.nanmean(v))
    return psi([1 - ref["rate"], ref["rate"]], [1 - rate, rate])


def psi_categorical(ref_share: dict, values: pd.Series) -> float:
    cur = values.fillna("missing").value_counts(normalize=True).to_dict()
    cats = sorted(set(ref_share) | set(cur))
    return psi([ref_share.get(c, 0.0) for c in cats], [cur.get(c, 0.0) for c in cats])


def status_from_psi(value: float) -> str:
    return "alert" if value >= PSI_ALERT else "warn" if value >= PSI_WARN else "stable"


def drift_report(reference: dict, feats: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, ref in reference["numeric"].items():
        vals = feats[col].to_numpy()
        if ref["type"] == "binary":
            rows.append({"feature": col, "psi": psi_binary(ref, vals), "ks_stat": np.nan, "ks_p": np.nan})
        else:
            ks = ks_2samp(ref["sample"], vals[~np.isnan(vals)])
            rows.append({"feature": col, "psi": psi_continuous(ref, vals), "ks_stat": float(ks.statistic),
                         "ks_p": float(ks.pvalue)})
    for col, share in reference["categorical"].items():
        rows.append({"feature": col, "psi": psi_categorical(share, feats[col]), "ks_stat": np.nan, "ks_p": np.nan})
    out = pd.DataFrame(rows)
    out["status"] = out["psi"].map(status_from_psi)
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def evaluate_system_alerts(snapshot: dict) -> list[dict]:
    """snapshot keys: p95_latency_ms, error_rate, fallback_rate, alert_rate_ratio."""
    alerts = []
    for metric, rule in SYSTEM_RULES.items():
        v = snapshot.get(metric)
        if v is None:
            continue
        level = "critical" if v >= rule["critical"] else "warn" if v >= rule["warn"] else None
        if level:
            alerts.append({"metric": metric, "value": float(v), "level": level})
    return alerts


def concept_drift_status(baseline_pr_auc: float, current_pr_auc: float) -> str:
    drop = (baseline_pr_auc - current_pr_auc) / baseline_pr_auc
    if drop >= CONCEPT_RULES["pr_auc_relative_drop_critical"]:
        return "critical"
    return "warn" if drop >= CONCEPT_RULES["pr_auc_relative_drop_warn"] else "ok"


# ---- simulated shifts used only by the demo -------------------------------------------------
def simulate_covariate_shift(feats: pd.DataFrame, seed=config.SEED) -> pd.DataFrame:
    """Spending inflation + more foreign traffic + new merchant mix."""
    rng = np.random.default_rng(seed)
    f = feats.copy()
    f["amount"] *= 1.8
    f["log_amount"] = np.log1p(f["amount"])
    f["amount_to_avg7d"] *= 1.8
    f["is_foreign"] = np.where(rng.random(len(f)) < 0.18, 1.0, f["is_foreign"])
    mask = rng.random(len(f)) < 0.25
    f.loc[mask, "merchant_category"] = "crypto_exchange"
    return f


def simulate_concept_shift(feats: pd.DataFrame, y: np.ndarray, seed=config.SEED) -> pd.DataFrame:
    """Fraudsters adapt: most fraud now looks domestic, daytime, on known devices."""
    rng = np.random.default_rng(seed)
    f = feats.copy()
    adapt = (y == 1) & (rng.random(len(f)) < 0.7)
    f.loc[adapt, ["is_foreign", "is_new_device", "is_night"]] = 0.0
    f.loc[adapt, "minutes_since_last_txn"] = f["minutes_since_last_txn"].median()
    f.loc[adapt, "txn_count_1h"] = 0.0
    return f


def run_drift_demo(artifact_dir: Path | None = None, data_path=config.DATA_PATH) -> dict:
    import joblib

    art = Path(artifact_dir or config.ARTIFACT_DIR)
    prep = load_prepared(data_path, art)
    ref = json.loads((art / "data_pipeline" / "reference_distribution.json").read_text())
    gbm = joblib.load(art / "model" / "model.joblib")
    meta = json.loads((art / "model" / "metadata.json").read_text())
    base_pr = meta["models"]["gbm"]["validation"]["pr_auc"]
    y = prep.y["test"]
    feats = prep.features["test"]

    def score(f):
        return gbm.predict_proba(prep.preprocessor.transform(f))[:, 1]

    scenarios = {
        "stable_test_window": feats,
        "covariate_shift": simulate_covariate_shift(feats),
        "concept_shift": simulate_concept_shift(feats, y),
    }
    out = {"thresholds": {"psi_warn": PSI_WARN, "psi_alert": PSI_ALERT, "ks_p_alert": KS_P_ALERT,
                          "system": SYSTEM_RULES, "concept": CONCEPT_RULES}, "baseline_validation_pr_auc": base_pr,
           "scenarios": {}}
    for name, f in scenarios.items():
        rep = drift_report(ref, f)
        pr = float(average_precision_score(y, score(f)))
        out["scenarios"][name] = {
            "max_psi": float(rep["psi"].max()), "features_in_alert": int((rep["status"] == "alert").sum()),
            "features_in_warn": int((rep["status"] == "warn").sum()),
            "top_features": rep.head(8).replace({np.nan: None}).to_dict(orient="records"),
            "psi_by_feature": {r.feature: float(r.psi) for r in rep.itertuples()},
            "pr_auc": pr, "concept_status": concept_drift_status(base_pr, pr),
            "retrain_triggered": bool((rep["status"] == "alert").sum() >= 2 or concept_drift_status(base_pr, pr) == "critical"),
        }
    # Week-by-week PSI on the real test period (should stay quiet)
    t = prep.raw["test"]["_ts"]
    edges = pd.date_range(t.min().normalize(), t.max().normalize() + pd.Timedelta(days=1), freq="6D", tz=t.dt.tz)
    out["test_windows"] = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = ((t >= a) & (t < b)).to_numpy()
        if m.sum() > 500:
            r = drift_report(ref, feats[m])
            out["test_windows"].append({"start": str(a.date()), "rows": int(m.sum()), "max_psi": float(r["psi"].max()),
                                        "pr_auc": float(average_precision_score(y[m], score(feats[m])))})
    out["system_alert_example"] = evaluate_system_alerts(
        {"p95_latency_ms": 310, "error_rate": 0.002, "fallback_rate": 0.12, "alert_rate_ratio": 1.1})
    d = art / "monitoring"
    d.mkdir(parents=True, exist_ok=True)
    (d / "drift_demo.json").write_text(json.dumps(out, indent=2, default=float))
    for name, s in out["scenarios"].items():
        print(f"{name:20s} max PSI {s['max_psi']:.3f} | alert feats {s['features_in_alert']} | PR-AUC {s['pr_auc']:.3f} "
              f"| concept {s['concept_status']} | retrain {s['retrain_triggered']}")
    return out


if __name__ == "__main__":
    run_drift_demo()
