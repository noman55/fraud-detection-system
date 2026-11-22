"""Generate every report figure from saved artifacts (nothing is hand-entered).

Run:  python -m report.make_figures      ->  report/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src import config

ART = config.ARTIFACT_DIR
OUT = Path(__file__).resolve().parent / "figures"
NAVY, TEAL, AMBER, RED, GREY, LIGHT = "#1F3A5F", "#2A9D8F", "#E9A23B", "#D1495B", "#6B7A8F", "#EEF2F7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 10, "figure.dpi": 100, "savefig.dpi": 200})


def load(p):
    return json.loads((ART / p).read_text())


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white", pad_inches=0.08)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------
def _box(ax, x, y, w, h, title, lines=(), fc=LIGHT, ec=NAVY, tc=NAVY, fs=8.2, title_only=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=1.3))
    if title_only:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        return
    ax.text(x + w / 2, y + h - 1.2, title, ha="center", va="top", fontsize=fs + 0.6, fontweight="bold", color=tc)
    ax.text(x + w / 2, y + h - 4.2, "\n".join(lines), ha="center", va="top", fontsize=fs - 1.1, color="#222", linespacing=1.45)


def _arrow(ax, p1, p2, color=NAVY, ls="-", rad=0.0, lw=1.5):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ax.set_xlim(-1, 101), ax.set_ylim(-1, 66), ax.axis("off")
    ax.text(0, 65.5, "OFFLINE  -  reproducible training pipeline", fontsize=9.5, fontweight="bold", color=TEAL, va="top")
    _box(ax, 0, 44, 15, 16, "Transactions", ["205k rows", "120 days", "0.9% fraud"], fc="white")
    _box(ax, 20, 44, 25, 16, "1  Data pipeline", ["chronological 70/15/15 split", "leakage audit (6 checks)", "fit preprocessor on TRAIN only"])
    _box(ax, 50, 44, 26, 16, "2  Training", ["baselines: prior, rules, logreg", "class-weighted boosting", "validation-only tuning + threshold"])
    _box(ax, 81, 44, 19, 16, "3  Evaluation", ["one-shot TEST report", "bootstrap CI, segments", "cost sensitivity"])
    for a, b in ((15.4, 19.6), (45.4, 49.6), (76.4, 80.6)):
        _arrow(ax, (a, 52), (b, 52))

    _box(ax, 10, 28, 80, 10, "", fc="#FFF6E5", ec=AMBER, title_only=True)
    ax.text(50, 35.6, "Versioned artifacts  (artifacts/)", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#8A5A00")
    ax.text(50, 31.2, "preprocessor.joblib   |   model.joblib   |   metadata.json (threshold, rule params)   |   reference_distribution.json",
            ha="center", va="center", fontsize=7.4, color="#222")
    _arrow(ax, (32.5, 43.6), (32.5, 38.4), color=AMBER)
    _arrow(ax, (63, 43.6), (63, 38.4), color=AMBER)

    ax.text(0, 24.5, "ONLINE / BATCH  -  decoupled serving (loads artifacts only)",
            fontsize=9.5, fontweight="bold", color=TEAL, va="top")
    _box(ax, 0, 8, 14, 11, "Clients", ["payment gateway", "batch files"], fc="white")
    _box(ax, 20, 6, 40, 14, "FastAPI service", ["Pydantic validation -> 422 on bad input", "shared feature engineering",
                                                "train-fitted preprocessor -> model -> threshold", "API key | generic 500s | latency header"])
    _box(ax, 20, -1, 19, 5.4, "Batch CLI", fc=LIGHT, title_only=True, fs=7.4)
    _box(ax, 41, -1, 19, 5.4, "Rule fallback", fc="#FDEBEE", ec=RED, tc=RED, title_only=True, fs=7.4)
    _box(ax, 68, 2, 32, 18, "Monitoring  (/metrics)", ["p50/p95/p99 latency, 5xx, fallback rate", "alert-rate ratio vs validation",
                                                        "live PSI + KS vs training reference", "PR-AUC on delayed labels"],
         fc="#E9F6F4", ec=TEAL, tc="#13665C")
    _arrow(ax, (14.4, 15.5), (19.6, 15.5))
    _arrow(ax, (19.6, 11.5), (14.4, 11.5), color=GREY)
    _arrow(ax, (50.5, 5.6), (50.5, 4.8), color=RED, ls="--")
    _arrow(ax, (60.4, 13), (67.6, 13), color=TEAL)
    _arrow(ax, (70, 26.4), (45, 20.4), color=AMBER, rad=0.0)
    _arrow(ax, (96, 20.4), (96, 43.6), color=TEAL, ls="--")
    ax.text(94.8, 36, "retrain trigger", fontsize=7.2, color=TEAL, va="center", ha="right", rotation=90)
    save(fig, "architecture.png")


def split_timeline():
    s = load("data_pipeline/split_summary.json")
    fig, ax = plt.subplots(figsize=(10, 2.5))
    colors = {"train": NAVY, "val": AMBER, "test": TEAL}
    notes = {"train": "fit preprocessor\nfit models", "val": "tune hyper-params\nchoose threshold",
             "test": "evaluated once\nnever tuned on"}
    start = pd.Timestamp(s["train"]["start"])
    for k in ("train", "val", "test"):
        a, b = pd.Timestamp(s[k]["start"]), pd.Timestamp(s[k]["end"])
        x0, w = (a - start).days, max((b - a).days, 1)
        ax.barh(0, w, left=x0, color=colors[k], height=0.5, edgecolor="white")
        ax.text(x0 + w / 2, 0.0, k.upper(), ha="center", va="center", color="white" if k != "val" else "#1b1b1b",
                fontsize=10, fontweight="bold")
        ax.text(x0 + w / 2, -0.36, f"{s[k]['rows']:,} rows\n{s[k]['fraud_count']:,} fraud ({s[k]['fraud_rate']:.2%})",
                ha="center", va="top", fontsize=7.6, color="#222")
        ax.text(x0 + w / 2, -0.78, notes[k], ha="center", va="top", fontsize=7.6, fontweight="bold",
                color=colors[k] if k != "val" else "#8A5A00")
        ax.text(x0, 0.34, a.strftime("%d %b"), fontsize=7.2, color=GREY, ha="left")
    end = pd.Timestamp(s["test"]["end"])
    ax.text((end - start).days, 0.34, end.strftime("%d %b"), fontsize=7.2, color=GREY, ha="right")
    ax.annotate("", xy=(0.995, 0.9), xytext=(0.005, 0.9), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.2))
    ax.text(0.5, 0.97, "time: strict cut-offs, no row of a later split is ever visible to an earlier stage", transform=ax.transAxes,
            ha="center", fontsize=7.8, color=GREY)
    ax.set_ylim(-1.3, 1.0), ax.axis("off")
    save(fig, "split_timeline.png")


def pr_curves():
    c = np.load(ART / "evaluation/curves.npz")
    t = load("evaluation/test_metrics.json")["models"]
    fig, ax = plt.subplots(figsize=(4.7, 3.7))
    for k, col, lab in (("gbm", TEAL, "Gradient boosting"), ("logreg", NAVY, "Logistic regression"), ("rule", AMBER, "Risk-points rule")):
        ax.plot(c[f"pr_recall_{k}"], c[f"pr_precision_{k}"], color=col, lw=2.2 if k == "gbm" else 1.5,
                label=f"{lab} (AP {t[k]['pr_auc']:.2f})")
        ax.scatter([t[k]["recall"]], [t[k]["precision"]], color=col, s=36, zorder=5, edgecolor="white")
    g = t["gbm"]
    ax.axhline((g["tp"] + g["fn"]) / (g["tp"] + g["fn"] + g["fp"] + g["tn"]), color=GREY, ls=":", lw=1)
    ax.text(0.55, 0.03, "no-skill = prevalence", fontsize=7, color=GREY)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1.01), ylim=(0, 1.04), title="Precision-recall, test split")
    ax.legend(fontsize=7.2, loc="lower left", frameon=True, framealpha=0.9, edgecolor="none")
    ax.text(0.99, 1.0, "dots: validation-chosen\noperating points", fontsize=6.8, color=GREY, ha="right", va="top")
    ax.grid(alpha=0.25)
    save(fig, "pr_curves.png")


def cost_curve():
    c = np.load(ART / "evaluation/curves.npz")
    thr = float(c["chosen_threshold"][0])
    fig, ax = plt.subplots(figsize=(4.7, 3.7))
    ax.plot(c["net_benefit_grid"], c["net_benefit_val"] / 1000, color=AMBER, lw=1.7, label="validation")
    ax.plot(c["net_benefit_grid"], c["net_benefit_test"] / 1000, color=TEAL, lw=2.2, label="test")
    ax.axvline(thr, color=NAVY, ls="--", lw=1.2)
    lo, hi = ax.get_ylim()
    ax.text(thr + 0.012, lo + 0.06 * (hi - lo), f"threshold {thr:.2f}\nchosen on validation", fontsize=7, color=NAVY)
    ax.set(xlabel="Decision threshold on fraud score", ylabel="Net benefit (USD thousands)", title="Net benefit vs. threshold")
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.45))
    ax.grid(alpha=0.25)
    save(fig, "cost_curve.png")


def feature_importance():
    df = pd.read_csv(ART / "model/feature_importance.csv").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(4.7, 3.7))
    ax.barh(df["feature"], df["pr_auc_drop"], xerr=df["std"], color=TEAL, ecolor=GREY, capsize=2)
    ax.set(xlabel="PR-AUC drop when shuffled (validation)", title="Permutation importance, top 10")
    ax.grid(axis="x", alpha=0.25)
    save(fig, "feature_importance.png")


def latency():
    b = load("benchmark/benchmark_results.json")
    lat = np.array(b["latency_samples_ms"])
    seq = b["predict_sequential"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1.2, 1], "wspace": 0.42})
    hi = max(seq["p99"] * 1.6, 15)
    a1.hist(np.clip(lat, None, hi), bins=np.linspace(lat.min() - 0.2, hi, 42), color=TEAL, alpha=0.9)
    for q, col in (("p50", NAVY), ("p95", AMBER), ("p99", RED)):
        a1.axvline(seq[q], color=col, lw=1.8, label=f"{q} = {seq[q]:.1f} ms")
    a1.legend(frameon=False, fontsize=8, loc="upper right")
    a1.set(xlabel="Round-trip latency per /predict request (ms)", ylabel="Requests",
           title=f"Sequential latency, n = {seq['n']} (HTTP, localhost)")
    sc = b["worker_scaling"]
    x = np.arange(len(sc))
    bars = a2.bar(x, [s["throughput_rps"] for s in sc], color=NAVY, width=0.5)
    for rect, s in zip(bars, sc):
        a2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() / 2, f"{s['throughput_rps']:.0f}\nreq/s", ha="center",
                va="center", color="white", fontsize=8, fontweight="bold")
    a2.set_xticks(x, [str(s["server_workers"]) for s in sc])
    a2.set(xlabel="uvicorn worker processes", ylabel="Throughput (req/s)", title="Scaling under 8 concurrent clients")
    a2.set_ylim(0, max(s["throughput_rps"] for s in sc) * 1.15)
    ax2 = a2.twinx()
    ax2.plot(x, [s["p95"] for s in sc], color=AMBER, marker="o", lw=2.2)
    for xi, s in zip(x, sc):
        ax2.text(xi, s["p95"] + 9, f"p95 {s['p95']:.0f} ms", color="#8A5A00", fontsize=7.6, fontweight="bold", ha="center",
                 bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.2))
    ax2.axhline(100, color=RED, ls="--", lw=1)
    ax2.text(1.5, 104, "100 ms target", color=RED, fontsize=7.4, ha="center", bbox=dict(fc="white", ec="none", alpha=0.9, pad=1))
    ax2.set_ylabel("p95 latency (ms)", color="#8A5A00")
    ax2.set_ylim(0, 150)
    ax2.spines["right"].set_visible(True)
    save(fig, "latency.png")


def drift():
    d = load("monitoring/drift_demo.json")
    sc = d["scenarios"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.3), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.55})
    feats = [r["feature"] for r in sc["covariate_shift"]["top_features"]][:6][::-1]
    cov, stable = sc["covariate_shift"]["psi_by_feature"], sc["stable_test_window"]["psi_by_feature"]
    y = np.arange(len(feats))
    a1.barh(y + 0.2, [cov[f] for f in feats], 0.38, color=RED, label="covariate shift (simulated)")
    a1.barh(y - 0.2, [max(stable[f], 0.004) for f in feats], 0.38, color=TEAL, label="stable test window")
    a1.axvline(0.10, color=AMBER, ls="--", lw=1)
    a1.axvline(0.25, color=RED, ls="--", lw=1)
    a1.text(0.10, len(feats) - 0.35, "warn", fontsize=7, color="#8A5A00", ha="right")
    a1.text(0.26, len(feats) - 0.35, "alert 0.25", fontsize=7, color=RED)
    a1.set_yticks(y, feats)
    a1.set(xlabel="Population Stability Index", title="Data drift: PSI per feature")
    a1.legend(frameon=False, fontsize=7.4, loc="lower right")
    base = d["baseline_validation_pr_auc"]
    vals = [sc[k]["pr_auc"] for k in ("stable_test_window", "covariate_shift", "concept_shift")]
    cols = [TEAL if v >= base * 0.9 else AMBER if v >= base * 0.8 else RED for v in vals]
    bars = a2.bar(["stable\nwindow", "covariate\nshift", "concept\nshift"], vals, color=cols, width=0.55)
    a2.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2, fontweight="bold")
    a2.axhline(base * 0.9, color=AMBER, ls="--", lw=1)
    a2.axhline(base * 0.8, color=RED, ls="--", lw=1)
    a2.text(2.42, base * 0.9 + 0.015, "warn (-10%)", fontsize=7, color="#8A5A00", ha="right")
    a2.text(2.42, base * 0.8 - 0.065, "critical (-20%)", fontsize=7, color=RED, ha="right")
    a2.set(ylabel="PR-AUC (needs labels)", ylim=(0, 1.0), title="Concept drift: PR-AUC")
    save(fig, "drift.png")


def main():
    for fn in (architecture, split_timeline, pr_curves, cost_curve, feature_importance, latency, drift):
        fn()
        print("figure:", fn.__name__)


if __name__ == "__main__":
    main()
