"""Evaluation metrics for imbalanced fraud scoring, plus the cost-based threshold search."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from src import config


def best_threshold_by_net_benefit(y, score, amount, review_cost=config.REVIEW_COST):
    """Return (threshold, net_benefit) maximising  sum(amount of caught fraud) - review_cost * (#alerts).

    An alert is raised when score >= threshold. A missed fraud costs its full amount, which is
    equivalent to maximising the amount *prevented* minus review cost.
    """
    y, score, amount = map(np.asarray, (y, score, amount))
    order = np.argsort(-score, kind="stable")
    s, gain = score[order], np.cumsum(y[order] * amount[order]) - review_cost * np.arange(1, len(y) + 1)
    group_end = np.r_[s[1:] != s[:-1], True]  # only cut between distinct score values
    idx = np.flatnonzero(group_end)
    best = idx[np.argmax(gain[idx])]
    if gain[best] <= 0:
        return float("inf"), 0.0  # raising no alerts is optimal
    return float(s[best]), float(gain[best])


def recall_at_precision(y, score, min_precision):
    p, r, _ = precision_recall_curve(y, score)
    ok = p[:-1] >= min_precision
    return float(r[:-1][ok].max()) if ok.any() else 0.0


def compute_metrics(y, score, amount, threshold, review_cost=config.REVIEW_COST) -> dict:
    y, score, amount = map(np.asarray, (y, score, amount))
    pred = (score >= threshold).astype(int)
    tp, fp = int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum())
    fn, tn = int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    prevented = float(amount[(pred == 1) & (y == 1)].sum())
    missed = float(amount[(pred == 0) & (y == 1)].sum())
    top = max(int(0.01 * len(y)), 1)
    top_idx = np.argsort(-score, kind="stable")[:top]
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "threshold": float(threshold) if np.isfinite(threshold) else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall_at_precision_80": recall_at_precision(y, score, 0.80),
        "recall_at_precision_50": recall_at_precision(y, score, 0.50),
        "precision_at_top_1pct": float(y[top_idx].mean()),
        "alerts": tp + fp, "alert_rate": (tp + fp) / len(y),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fraud_amount_prevented": prevented, "fraud_amount_missed": missed,
        "review_cost": review_cost * (tp + fp),
        "net_benefit": prevented - review_cost * (tp + fp),
        "net_benefit_pct_of_fraud_loss": (prevented - review_cost * (tp + fp)) / max(prevented + missed, 1e-9),
    }
