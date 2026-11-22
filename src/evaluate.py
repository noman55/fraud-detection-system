"""One-shot evaluation on the held-out TEST split.

Thresholds come from `artifacts/model/metadata.json` (chosen on validation) and are applied UNCHANGED.

Run:  python -m src.evaluate
Outputs (artifacts/evaluation/): test_metrics.json, curves.npz
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src import config
from src.data_pipeline import load_prepared
from src.features import rule_score
from src.metrics import best_threshold_by_net_benefit, compute_metrics

MODEL_LABELS = {"prior": "Prior (constant)", "rule": "Risk-points rule", "logreg": "Logistic regression",
                "gbm": "Gradient boosting (final)"}


def score_all(prep, meta: dict, model_dir: Path, split: str) -> dict[str, np.ndarray]:
    X = prep.preprocessor.transform(prep.features[split])
    logreg = joblib.load(model_dir / "baseline_logreg.joblib")
    gbm = joblib.load(model_dir / "model.joblib")
    return {
        "prior": np.full(len(X), prep.y["train"].mean()),
        "rule": rule_score(prep.features[split], meta["models"]["rule"]["amount_p95"]),
        "logreg": logreg.predict_proba(X)[:, 1],
        "gbm": gbm.predict_proba(X)[:, 1],
    }


def bootstrap_ci(y, a, b=None, n=300, seed=config.SEED):
    rng = np.random.default_rng(seed)
    aps, deltas = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        pa = average_precision_score(y[i], a[i])
        aps.append(pa)
        if b is not None:
            deltas.append(pa - average_precision_score(y[i], b[i]))
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return ci(aps), (ci(deltas) if deltas else None)


def segment_table(prep, y, score, thr) -> list[dict]:
    f, pred = prep.features["test"], score >= thr
    segs = {
        "Foreign country": f["is_foreign"] == 1, "Domestic": f["is_foreign"] == 0,
        "New device": f["is_new_device"] == 1, "Known device": f["is_new_device"] == 0,
        "Night (00-06h)": f["is_night"] == 1, "Daytime": f["is_night"] == 0,
        "Domestic + known device": (f["is_foreign"] == 0) & (f["is_new_device"] == 0),
    }
    rows = []
    for name, mask in segs.items():
        m = mask.to_numpy()
        pos = y[m].sum()
        rows.append({
            "segment": name, "transactions": int(m.sum()), "frauds": int(pos),
            "recall": float(pred[m][y[m] == 1].mean()) if pos else None,
            "precision": float(y[m][pred[m]].mean()) if pred[m].any() else None,
        })
    return rows


def cost_sensitivity(prep, scores, meta) -> list[dict]:
    yv, yt = prep.y["val"], prep.y["test"]
    av, at = prep.raw["val"]["amount"].to_numpy(), prep.raw["test"]["amount"].to_numpy()
    rows = []
    for rc in (1.0, 2.0, 5.0, 10.0, 25.0, 50.0):
        thr, _ = best_threshold_by_net_benefit(yv, meta["_val_scores"]["gbm"], av, rc)
        m = compute_metrics(yt, scores["gbm"], at, thr, rc)
        rows.append({"review_cost": rc, "threshold": m["threshold"], "alerts": m["alerts"],
                     "precision": m["precision"], "recall": m["recall"], "net_benefit": m["net_benefit"]})
    return rows


def run_evaluation(artifact_dir: Path | None = None, data_path=config.DATA_PATH, n_boot: int = 300) -> dict:
    art = Path(artifact_dir or config.ARTIFACT_DIR)
    prep = load_prepared(data_path, art)
    meta = json.loads((art / "model" / "metadata.json").read_text())
    y_val, y_test = prep.y["val"], prep.y["test"]
    amt_test = prep.raw["test"]["amount"].to_numpy()

    meta["_val_scores"] = score_all(prep, meta, art / "model", "val")
    scores = score_all(prep, meta, art / "model", "test")
    results = {}
    for k in MODEL_LABELS:
        thr = meta["models"][k]["threshold"]
        results[k] = compute_metrics(y_test, scores[k], amt_test, np.inf if thr is None else thr)
        results[k]["label"] = MODEL_LABELS[k]
    results["gbm"]["pr_auc_ci95"], results["gbm"]["pr_auc_delta_vs_logreg_ci95"] = bootstrap_ci(
        y_test, scores["gbm"], scores["logreg"], n_boot)
    results["rule"]["pr_auc_ci95"], _ = bootstrap_ci(y_test, scores["rule"], None, n_boot)
    results["logreg"]["pr_auc_ci95"], _ = bootstrap_ci(y_test, scores["logreg"], None, n_boot)

    alert_all = compute_metrics(y_test, np.ones(len(y_test)), amt_test, 0.5)
    summary = {
        "test_rows": int(len(y_test)), "test_frauds": int(y_test.sum()), "test_fraud_rate": float(y_test.mean()),
        "total_fraud_amount": float(amt_test[y_test == 1].sum()),
        "models": results,
        "alert_on_everything_net_benefit": alert_all["net_benefit"],
        "cost_sensitivity": cost_sensitivity(prep, scores, meta),
        "segments": segment_table(prep, y_test, scores["gbm"], meta["models"]["gbm"]["threshold"]),
        "validation_vs_test_pr_auc": {k: [meta["models"][k]["validation"]["pr_auc"], results[k]["pr_auc"]]
                                      for k in MODEL_LABELS},
    }

    # Net benefit as a function of threshold (test), for the cost curve figure
    grid = np.unique(np.quantile(scores["gbm"], np.linspace(0.90, 0.9999, 250)))
    curves = {
        "net_benefit_grid": grid,
        "net_benefit_test": np.array([compute_metrics(y_test, scores["gbm"], amt_test, g)["net_benefit"] for g in grid]),
        "net_benefit_val": np.array([compute_metrics(y_val, meta["_val_scores"]["gbm"],
                                                     prep.raw["val"]["amount"].to_numpy(), g)["net_benefit"] for g in grid]),
        "chosen_threshold": np.array([meta["models"]["gbm"]["threshold"]]),
        "y_test": y_test, "score_gbm": scores["gbm"], "score_logreg": scores["logreg"], "score_rule": scores["rule"],
    }
    for k in ("gbm", "logreg", "rule"):
        p, r, _ = precision_recall_curve(y_test, scores[k])
        curves[f"pr_precision_{k}"], curves[f"pr_recall_{k}"] = p, r

    out = art / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "test_metrics.json").write_text(json.dumps(summary, indent=2, default=float))
    np.savez_compressed(out / "curves.npz", **curves)
    g = results["gbm"]
    print(f"TEST gbm: PR-AUC {g['pr_auc']:.3f} CI{np.round(g['pr_auc_ci95'], 3)} | ROC-AUC {g['roc_auc']:.3f} | "
          f"P {g['precision']:.3f} R {g['recall']:.3f} F1 {g['f1']:.3f} | net benefit ${g['net_benefit']:,.0f}")
    return summary


if __name__ == "__main__":
    run_evaluation()
