"""Model engineering: baselines, class-weighted gradient boosting, validation-only tuning, export.

Run:  python -m src.train
Every model-selection decision (hyper-parameters AND decision threshold) uses the VALIDATION
split only. The TEST split is touched exclusively by src/evaluate.py.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from src import config
from src.data_pipeline import Prepared, load_prepared, run_data_pipeline
from src.features import rule_score
from src.metrics import best_threshold_by_net_benefit, compute_metrics


def _search_space(rng: np.random.Generator, pos_ratio: float) -> dict:
    mode = rng.choice(["none", "sqrt", "balanced"])
    weight = {"none": 1.0, "sqrt": float(np.sqrt(pos_ratio)), "balanced": float(pos_ratio)}[mode]
    return {
        "learning_rate": float(rng.choice([0.03, 0.05, 0.1])),
        "max_leaf_nodes": int(rng.choice([15, 31, 63])),
        "min_samples_leaf": int(rng.choice([20, 50, 100])),
        "l2_regularization": float(rng.choice([0.0, 1.0, 10.0])),
        "class_weight_mode": str(mode),
        "positive_class_weight": weight,
    }


def _fit_hgb(params: dict, X, y, seed=config.SEED) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
        min_samples_leaf=params["min_samples_leaf"], l2_regularization=params["l2_regularization"],
        class_weight={0: 1.0, 1: params["positive_class_weight"]},
        max_iter=400, early_stopping=True, validation_fraction=0.1, n_iter_no_change=20,
        scoring="average_precision", random_state=seed,
    )
    return model.fit(X, y)


def _permutation_importance(model, prep, feats: pd.DataFrame, y, n_repeats=3, seed=config.SEED) -> pd.DataFrame:
    """PR-AUC drop when one ENGINEERED feature is shuffled (computed on the validation split)."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, model.predict_proba(prep.transform(feats))[:, 1])
    rows = []
    for col in feats.columns:
        drops = []
        for _ in range(n_repeats):
            shuffled = feats.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            drops.append(base - average_precision_score(y, model.predict_proba(prep.transform(shuffled))[:, 1]))
        rows.append({"feature": col, "pr_auc_drop": float(np.mean(drops)), "std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False).reset_index(drop=True)


def train_models(prep: Prepared, artifact_dir: Path | None = None, n_trials: int = 14) -> dict:
    out = Path(artifact_dir or config.ARTIFACT_DIR) / "model"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    X = {k: prep.preprocessor.transform(v) for k, v in prep.features.items()}
    y, amount = prep.y, {k: prep.raw[k]["amount"].to_numpy() for k in prep.raw}
    pos_ratio = float((y["train"] == 0).sum() / max((y["train"] == 1).sum(), 1))
    models, val_scores = {}, {}

    # 1) Prior baseline: constant score (random-guess floor; PR-AUC equals prevalence)
    val_scores["prior"] = np.full(len(y["val"]), float(y["train"].mean()))
    models["prior"] = {"threshold": float("inf"), "description": "Constant training prevalence; never alerts"}

    # 2) Interpretable risk-points rule (also the serving fallback)
    amount_p95 = float(np.percentile(prep.features["train"]["amount"].dropna(), 95))
    val_scores["rule"] = rule_score(prep.features["val"], amount_p95)
    thr, _ = best_threshold_by_net_benefit(y["val"], val_scores["rule"], amount["val"])
    models["rule"] = {"threshold": thr, "amount_p95": amount_p95,
                      "description": "Risk points: amount>p95, foreign, new device, night, >=3 txns/1h"}

    # 3) Logistic regression with balanced class weights
    best_lr = None
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X["train"], y["train"])
        ap = average_precision_score(y["val"], lr.predict_proba(X["val"])[:, 1])
        if best_lr is None or ap > best_lr[0]:
            best_lr = (ap, C, lr)
    val_scores["logreg"] = best_lr[2].predict_proba(X["val"])[:, 1]
    thr, _ = best_threshold_by_net_benefit(y["val"], val_scores["logreg"], amount["val"])
    models["logreg"] = {"threshold": thr, "C": best_lr[1], "description": "Logistic regression, class_weight=balanced"}
    joblib.dump(best_lr[2], out / "baseline_logreg.joblib")

    # 4) Gradient boosting: class-weighted loss + validation-based random search
    rng = np.random.default_rng(config.SEED)
    trials = []
    for i in range(n_trials):
        params = _search_space(rng, pos_ratio)
        m = _fit_hgb(params, X["train"], y["train"])
        ap = float(average_precision_score(y["val"], m.predict_proba(X["val"])[:, 1]))
        trials.append({"trial": i, **params, "val_pr_auc": ap, "n_iter": int(m.n_iter_)})
        if i == 0 or ap > max(t["val_pr_auc"] for t in trials[:-1]):
            best_model, best_params = m, params
    val_scores["gbm"] = best_model.predict_proba(X["val"])[:, 1]
    thr, _ = best_threshold_by_net_benefit(y["val"], val_scores["gbm"], amount["val"])
    models["gbm"] = {"threshold": thr, "params": best_params, "n_iter": int(best_model.n_iter_),
                     "description": "HistGradientBoosting, class-weighted loss, early stopping"}
    joblib.dump(best_model, out / "model.joblib")

    importance = _permutation_importance(best_model, prep.preprocessor, prep.features["val"], y["val"])
    importance.to_csv(out / "feature_importance.csv", index=False)
    pd.DataFrame(trials).sort_values("val_pr_auc", ascending=False).to_csv(out / "search_results.csv", index=False)

    metadata = {
        "model_type": "HistGradientBoostingClassifier",
        "decision_model": "gbm",
        "score_semantics": "Uncalibrated fraud score in [0,1]; compare against `models.gbm.threshold`.",
        "models": {k: {**v, "threshold": (v["threshold"] if np.isfinite(v["threshold"]) else None),
                       "validation": compute_metrics(y["val"], val_scores[k], amount["val"], v["threshold"])}
                   for k, v in models.items()},
        "positive_class_weight_ratio_neg_to_pos": pos_ratio,
        "n_search_trials": n_trials,
        "feature_names_out": [str(n) for n in prep.preprocessor.get_feature_names_out()],
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
        "review_cost": config.REVIEW_COST,
        "train_rows": int(len(y["train"])),
        "training_seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2, default=float))
    print(f"Best GBM params: {best_params} | val PR-AUC {metadata['models']['gbm']['validation']['pr_auc']:.3f} "
          f"| threshold {thr:.4f}")
    return metadata


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)
    train_models(load_prepared() if (config.ARTIFACT_DIR / "data_pipeline" / "preprocessor.joblib").exists()
                 else run_data_pipeline())
