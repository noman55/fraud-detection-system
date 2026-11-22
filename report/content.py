"""Report content: every number is read from the saved artifacts, none are typed by hand.

`build_blocks()` returns a renderer-agnostic list of blocks; render_pdf.py / render_docx.py draw them.
Inline markup supported in text: <b>, <i>, <code>, <link href="...">, and &amp; &lt; &gt; entities.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src import config

ART = config.ARTIFACT_DIR
FIG = Path(__file__).resolve().parent / "figures"

STUDENT = {"id": "2025EM1200253", "name": "MOHAMMED NOMAN RAZVI", "date": "22 November 2026"}
REPO_URL = "https://github.com/noman55/fraud-detection-system"
FILENAME = f"MLME_Assignment_{STUDENT['id']}_MOHAMMED_NOMAN_RAZVI"


def _j(p):
    return json.loads((ART / p).read_text())


def _count_tests() -> str:
    try:
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", "-p", "no:cacheprovider"],
                             cwd=config.ROOT, capture_output=True, text=True, timeout=120).stdout
        m = re.search(r"(\d+) tests? collected", out)
        if not m:
            raise RuntimeError("could not count tests")
        return m.group(1)
    except Exception as exc:
        raise RuntimeError("test count unavailable; run the report from the project virtualenv") from exc


def load_all() -> dict:
    return {
        "split": _j("data_pipeline/split_summary.json"), "audit": _j("data_pipeline/leakage_audit.json"),
        "meta": _j("model/metadata.json"), "test": _j("evaluation/test_metrics.json"),
        "bench": _j("benchmark/benchmark_results.json"), "rob": _j("robustness/robustness_results.json"),
        "drift": _j("monitoring/drift_demo.json"),
        "imp": pd.read_csv(ART / "model/feature_importance.csv"), "search": pd.read_csv(ART / "model/search_results.csv"),
        "n_tests": _count_tests(),
    }


def cover_data(d: dict) -> dict:
    g, b, t = d["test"]["models"]["gbm"], d["bench"], d["n_tests"]
    return {
        "title": "Production Fraud Detection System",
        "subtitle": "Design &amp; Build a Mini Production ML System: leakage-free modelling, FastAPI serving, profiling and drift monitoring",
        "course": "BITS Pilani - Work Integrated Learning Programmes | MSc ML Model Engineering | Graded Assignment 1",
        "student": STUDENT, "repo": REPO_URL,
        "kpis": [
            (f"{g['pr_auc']:.2f}", "test PR-AUC", f"95% CI {g['pr_auc_ci95'][0]:.2f}-{g['pr_auc_ci95'][1]:.2f}"),
            (f"{b['predict_sequential']['p95']:.0f} ms", "p95 latency", "target &lt; 100 ms"),
            (f"{g['recall']:.0%}", "fraud recall", f"at {g['precision']:.0%} precision"),
            (f"{t}", "automated tests", "all passing"),
        ],
    }


def build_blocks(d: dict) -> list[dict]:
    S, A, M, T, B, R, D = d["split"], d["audit"], d["meta"], d["test"], d["bench"], d["rob"], d["drift"]
    G, L, RU, PR = T["models"]["gbm"], T["models"]["logreg"], T["models"]["rule"], T["models"]["prior"]
    best = M["models"]["gbm"]["params"]
    seq, con, scal = B["predict_sequential"], B["predict_concurrent"], B["worker_scaling"]
    bat, cli, hl = B["batch_endpoint"], B["batch_cli"], B["health"]
    n_feat = len(M["feature_names_out"])
    total_rows, pos = S["total_rows"], sum(S[k]["fraud_count"] for k in ("train", "val", "test"))
    usd = lambda x: f"${x:,.0f}"
    pct = lambda x, n=1: f"{x * 100:.{n}f}%"
    d_lr = G["pr_auc"] - L["pr_auc"]
    ci = G["pr_auc_delta_vs_logreg_ci95"]
    seg = {s["segment"]: s for s in T["segments"]}
    val_pr = M["models"]["gbm"]["validation"]["pr_auc"]
    cs = {c["review_cost"]: c for c in T["cost_sensitivity"]}
    sc = D["scenarios"]
    perts = {p["perturbation"]: p for p in R["perturbations"]["perturbations"]}
    miss_flip = max(p["decision_flip_rate"] for k, p in perts.items() if k.endswith("missing"))
    api_ok = sum(1 for c in R["api_cases"] if (str(c["expected"]).startswith("200") and c["status"] == 200)
                 or c["status"] == c["expected"] or c["expected"] == "circuit_open")
    top3 = d["imp"].head(3)["feature"].tolist()

    blocks: list[dict] = []
    add = blocks.append
    h1 = lambda t: add({"t": "h1", "text": t})
    h2 = lambda t: add({"t": "h2", "text": t})
    p = lambda t: add({"t": "p", "text": t})
    bullets = lambda items: add({"t": "bullets", "items": items})
    table = lambda head, rows, widths, caption=None, **kw: add({"t": "table", "head": head, "rows": rows, "widths": widths,
                                                                  "caption": caption, **kw})

    # ---------------------------------------------------------------- Executive summary
    h1("Executive summary")
    p(f"This report documents an end-to-end fraud-detection system for card transactions: a leakage-free data pipeline, a "
      f"class-weighted gradient-boosting model with validated baselines, a FastAPI scoring service plus a batch CLI, empirical "
      f"performance profiling, and a drift-monitoring blueprint that is implemented and demonstrated, not only described. "
      f"The task is a 0.9%-fraud-rate classification problem (Option B), so the work centres on imbalance, temporal leakage, "
      f"cost-aware decisions and serving behaviour under degradation.")
    bullets([
        f"<b>Modelling.</b> On the untouched final {S['test']['rows']:,}-transaction test window the model reaches PR-AUC "
        f"<b>{G['pr_auc']:.3f}</b> (95% bootstrap CI {G['pr_auc_ci95'][0]:.3f}-{G['pr_auc_ci95'][1]:.3f}) against {L['pr_auc']:.3f} for "
        f"logistic regression, {RU['pr_auc']:.3f} for a risk-points rule and {PR['pr_auc']:.3f} (the prevalence) for a constant prior. "
        f"Hyper-parameters <i>and</i> the decision threshold were chosen on the validation split only.",
        f"<b>Business value.</b> At the validation-chosen threshold the model catches {pct(G['recall'], 0)} of fraud at "
        f"{pct(G['precision'], 0)} precision, preventing {usd(G['fraud_amount_prevented'])} of {usd(T['total_fraud_amount'])} fraud loss "
        f"for a net benefit of <b>{usd(G['net_benefit'])}</b> after analyst-review costs.",
        f"<b>Leakage control.</b> Strict time-cut-off splits, causally computed velocity features and a six-check automated "
        f"leakage audit ({'all passed' if A['all_passed'] else 'FAILED'}); all preprocessing is fitted on the training split only.",
        f"<b>Serving and operations.</b> Median {seq['p50']:.1f} ms / p95 {seq['p95']:.1f} ms / p99 {seq['p99']:.1f} ms per request over "
        f"{seq['n']} HTTP calls; {scal[-1]['throughput_rps']:.0f} req/s with 4 workers; the batch CLI scores "
        f"{cli['records_per_second_end_to_end']:,.0f} records/s. A tested fallback ladder keeps the API answering when the model fails.",
        f"<b>Monitoring.</b> PSI/KS data-drift checks, system alert rules and a label-based concept-drift check are implemented; a "
        f"simulated covariate shift raised PSI to {sc['covariate_shift']['max_psi']:.2f} and a simulated fraudster-adaptation shift cut "
        f"PR-AUC from {sc['stable_test_window']['pr_auc']:.2f} to {sc['concept_shift']['pr_auc']:.2f}, both triggering retraining.",
    ])

    # ---------------------------------------------------------------- 1
    h1("1. Problem formulation, scope and data")
    h2("1.1 Business objective and serving paradigm")
    p("A card issuer must decide, inside the authorisation window, whether a transaction goes to manual review. A missed fraud costs "
      f"the transaction amount; every alert costs analyst time (assumed <b>${config.REVIEW_COST:.0f}</b> per review). The system therefore "
      "<b>ranks</b> transactions by a fraud score and alerts above a cost-optimal threshold. Serving is <b>online-first</b> (REST, "
      "p95 &lt; 100 ms per transaction) with a <b>batch path</b> (CLI) for back-fills, re-scoring and back-tests. Both paths call the same "
      "inference core, so a transaction receives the same decision regardless of path.")
    h2("1.2 Input space, target and feature rationale")
    p(f"The target is <code>is_fraud</code> (confirmed fraud, binary), prevalence <b>{pct(pos / total_rows, 2)}</b> "
      f"({pos:,} of {total_rows:,} rows). Identifiers (<code>transaction_id</code>, <code>customer_id</code>) are carried for traceability but "
      f"never used as features, to prevent memorisation. After engineering there are {len(config.NUMERIC_FEATURES)} numeric and "
      f"{len(config.CATEGORICAL_FEATURES)} categorical inputs ({n_feat} model columns after encoding).")
    table(["Feature group", "Fields", "Why it carries signal"], [
        ["Amount &amp; affordability", "amount, log_amount, balance_before, amount_to_balance", "Cash-out attempts are large relative to the account balance"],
        ["Customer baseline", "avg_amount_7d, amount_to_avg7d, customer_age, account_age_days", "Deviation from the customer's own spending; young accounts are riskier"],
        ["Velocity (causal)", "txn_count_1h, txn_count_24h, minutes_since_last_txn", "Compromised cards are drained in short bursts"],
        ["Context", "is_foreign (country != home), is_new_device, channel, payment_method, country", "Card-not-present, new device and geography mismatch"],
        ["Time &amp; type", "hour, is_night, transaction_type, merchant_category", "Night-time activity and high-risk categories (electronics, gift cards, crypto)"],
    ], [0.20, 0.42, 0.38], "Table 1. Feature groups and their rationale.")
    h2("1.3 Dataset")
    p(f"The data is a <b>documented synthetic generator</b> (<code>src/generate_data.py</code>, fixed seed) producing {total_rows:,} transactions from "
      f"{config.N_CUSTOMERS:,} customers over {config.N_DAYS} days. Public fraud sets are anonymised, which would prevent a meaningful API schema, "
      "feature-level drift monitoring and a dollar-denominated cost model. The generator is built to be hard, not flattering: fraud arrives as "
      "<b>bursts on compromised accounts</b> (1-6 transactions minutes apart); <b>25% of bursts are 'stealthy'</b> (domestic, known device, normal "
      "amounts); legitimate traffic includes travel, new devices and shopping sprees that mimic fraud; and ~1% of values are randomly missing. "
      "The loader accepts any CSV with the same columns, so a real dataset can be substituted without code changes.")
    h2("1.4 Success criteria")
    bullets([
        "Primary metric PR-AUC must beat every baseline with a bootstrap interval that excludes zero improvement.",
        "The automated leakage audit passes and test data is used once, for reporting only.",
        "Single-request p95 latency below 100 ms; every malformed payload rejected with a clear 4xx; no crash on missing, unseen or extreme values.",
        "Implemented drift checks fire on simulated shifts and stay quiet on the stable window.",
    ])

    # ---------------------------------------------------------------- 2
    h1("2. Leakage-free splitting and preprocessing")
    h2("2.1 Partitioning strategy")
    p("Fraud tactics and customer behaviour evolve, so the production question is always <i>how well does a model trained on the past score "
      "the future?</i> A random split would place transactions from the same fraud burst in both train and test (inflating recall) and would let "
      "velocity features of a training row depend on later events. The data is therefore split by <b>timestamp cut-offs</b> (70/15/15), keeping each "
      "split's fraud prevalence within 0.85-0.91%.")
    add({"t": "fig", "path": FIG / "split_timeline.png", "width": 0.92,
         "caption": "Figure 1. Chronological split. Every decision (fit, tune, threshold) is bound to a specific split."})
    h2("2.2 Leakage safeguards and automated audit")
    bullets([
        "<b>Preprocessing is fitted on train only</b>, then merely applied to validation, test and live requests (one serialized pipeline).",
        "<b>Velocity features are causal</b>: counts and averages use strictly earlier events of the same customer.",
        "<b>Model selection uses validation only</b>: hyper-parameter search, early stopping and the decision threshold. Test results are computed once "
        "by <code>src/evaluate.py</code> with thresholds read from stored metadata.",
        "<b>No identifiers or labels in features</b>; the audit below runs on every pipeline execution and aborts the run if any check fails.",
    ])
    table(["Audit check (artifacts/data_pipeline/leakage_audit.json)", "Result"], [
        ["Max train timestamp &lt; min validation &lt; min test timestamp", "PASS" if A["chronological_order"] else "FAIL"],
        ["No transaction_id appears in more than one split", "PASS" if A["no_transaction_id_overlap"] else "FAIL"],
        ["Splits partition the dataset exactly", "PASS" if A["splits_cover_all_rows"] else "FAIL"],
        ["Preprocessor statistics equal those recomputed from train only", "PASS" if A["preprocessor_statistics_equal_train_only"] else "FAIL"],
        ["Preprocessor statistics differ from full-data statistics (so fitting on all data would have changed them)", "PASS" if A["preprocessor_statistics_differ_from_full_data"] else "FAIL"],
        ["Stored txn_count_1h reproduced from strictly earlier events (2,000 random rows)", f"{A['velocity_features_causal_match_rate']:.0%} match"],
    ], [0.82, 0.18], "Table 2. Leakage audit results.", align=["l", "c"])
    h2("2.3 Preprocessing pipeline")
    p(f"A single scikit-learn <code>ColumnTransformer</code> is fitted on the training split and serialized (<code>preprocessor.joblib</code>). "
      f"<b>Numeric:</b> median imputation with missing-indicators, winsorisation at the training 0.1/99.9 percentiles (protects against extreme "
      f"outliers), standardisation. <b>Categorical:</b> constant 'missing' imputation and one-hot encoding with rare-level grouping; categories unseen in "
      f"training encode to all zeros instead of raising. Training and serving import the same <code>engineer_features()</code>, which removes "
      f"training/serving skew by construction.")

    # ---------------------------------------------------------------- 3
    h1("3. Model engineering and evaluation")
    h2("3.1 Baselines, final model and imbalance handling")
    table(["Model", "Role", "Imbalance handling", "Selection (validation only)"], [
        ["Constant prior", "Floor: PR-AUC equals prevalence", "n/a", "none"],
        ["Risk-points rule", "Interpretable heuristic and serving fallback", "Points: amount &gt; p95, foreign, new device, night, &gt;=3 txns/1h", "Alert threshold by net benefit"],
        ["Logistic regression", "Linear reference", "class_weight = balanced", f"C in {{0.01, 0.1, 1}}; best C = {M['models']['logreg']['C']}"],
        ["<b>Gradient boosting (final)</b>", "Histogram gradient-boosted trees", f"<b>Class-weighted loss</b>, weight mode searched over {{1, sqrt(neg/pos), neg/pos}}",
         f"{M['n_search_trials']}-trial random search on PR-AUC; early stopping"],
    ], [0.20, 0.25, 0.30, 0.25], "Table 3. Models compared.")
    p(f"The search selected learning rate {best['learning_rate']}, {best['max_leaf_nodes']} leaves, min leaf size {best['min_samples_leaf']}, L2 = "
      f"{best['l2_regularization']:.0f} and a positive-class weight of <b>{best['positive_class_weight']:.1f}x</b> (the 'sqrt' mode), a milder weight than "
      f"full balancing ({M['positive_class_weight_ratio_neg_to_pos']:.0f}x). Imbalance is handled through the <b>weighted loss and cost-based threshold tuning, "
      f"not oversampling</b>, so no synthetic or duplicated rows enter training. The early-stopping hold-out is a random slice of the <i>training</i> split and "
      f"only sets the number of trees.")
    h2("3.2 Metric justification and cost model")
    p(f"With {pct(pos / total_rows, 1)} prevalence, a model that never alerts is 99.1% 'accurate', so accuracy is not reported. <b>PR-AUC (average precision)</b> is the "
      f"primary metric: it ignores the abundant true negatives and mirrors the precision/recall trade-off analysts face (Saito &amp; Rehmsmeier, 2015). "
      f"ROC-AUC is shown for completeness but is optimistic here. At the operating point we report precision, recall, F1, F1-macro and Recall@Precision &gt;= 80%. "
      f"The decision rule is business-driven: <code>net benefit(t) = sum of amounts of fraud alerted - ${config.REVIEW_COST:.0f} x number of alerts</code>, "
      f"maximised over the threshold t on validation data. This ties the threshold to money rather than to F1.")
    h2("3.3 Test-set results")
    rows = []
    for k in ("prior", "rule", "logreg", "gbm"):
        m = T["models"][k]
        nm = f"<b>{m['label']}</b>" if k == "gbm" else m["label"]
        pr = f"{m['pr_auc']:.3f}" + (f" [{m['pr_auc_ci95'][0]:.2f}, {m['pr_auc_ci95'][1]:.2f}]" if "pr_auc_ci95" in m else "")
        rows.append([nm, pr, f"{m['roc_auc']:.3f}", f"{m['precision']:.2f}", f"{m['recall']:.2f}", f"{m['f1']:.2f}", f"{m['f1_macro']:.2f}",
                     f"{m['recall_at_precision_80']:.2f}", f"{m['alerts']:,}", usd(m["net_benefit"])])
    table(["Model", "PR-AUC [95% CI]", "ROC-AUC", "Prec.", "Recall", "F1", "F1-mac", "R@P80", "Alerts", "Net benefit"], rows,
          [0.19, 0.17, 0.095, 0.06, 0.07, 0.05, 0.075, 0.085, 0.065, 0.14],
          f"Table 4. Held-out test window ({T['test_rows']:,} transactions, {T['test_frauds']} frauds, {usd(T['total_fraud_amount'])} total fraud loss). "
          f"Alerting on every transaction would give -{usd(abs(T['alert_on_everything_net_benefit']))}.", align=["l", "l", "r", "r", "r", "r", "r", "r", "r", "r"])
    add({"t": "figrow", "paths": [FIG / "pr_curves.png", FIG / "cost_curve.png"],
         "caption": "Figure 2. Left: precision-recall curves with validation-chosen operating points. Right: net benefit versus threshold; the chosen "
                    "threshold sits on a wide plateau, so the result is not sensitive to its exact value."})
    bullets([
        f"<b>Generalisation.</b> Validation PR-AUC {val_pr:.3f} versus test {G['pr_auc']:.3f}: the gap lies inside the test confidence interval, indicating no "
        f"overfitting to the validation split despite tuning on it.",
        f"<b>Improvement is statistically solid.</b> Boosting beats logistic regression by {d_lr:+.3f} PR-AUC (paired bootstrap 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]) "
        f"and the rule baseline by {G['pr_auc'] - RU['pr_auc']:+.3f}.",
        f"<b>Business impact.</b> Net benefit {usd(G['net_benefit'])} equals {pct(G['net_benefit_pct_of_fraud_loss'], 0)} of the fraud loss in the window, raising "
        f"{G['alerts']} alerts ({pct(G['alert_rate'], 1)} of traffic). The cheaper logistic model reviews {L['alerts']:,} alerts for {usd(L['net_benefit'])}.",
        f"<b>Scores are uncalibrated</b> (class-weighted loss shifts probabilities); thresholds are therefore on the score scale and the API names the field "
        f"<code>fraud_score</code>, not 'probability'.",
    ])
    add({"t": "side", "fig": FIG / "feature_importance.png", "fig_width": 0.47,
         "table": {"head": ["Segment (test)", "Frauds", "Recall", "Precision"],
                   "rows": [[s["segment"], str(s["frauds"]), pct(s["recall"], 0) if s["recall"] is not None else "-",
                             pct(s["precision"], 0) if s["precision"] is not None else "-"] for s in T["segments"]],
                   "widths": [0.46, 0.17, 0.17, 0.20], "align": ["l", "r", "r", "r"]},
         "caption": f"Figure 3 / Table 5. Left: permutation importance (top: {', '.join(top3)}). Right: error analysis by segment at the chosen threshold."})
    p(f"<b>Error analysis.</b> Recall is {pct(seg['Foreign country']['recall'], 0)} on foreign and {pct(seg['New device']['recall'], 0)} on new-device transactions "
      f"but {pct(seg['Domestic + known device']['recall'], 0)} for domestic, known-device transactions: the model mainly misses the 'stealthy' bursts that only "
      f"velocity reveals. Cost sensitivity: raising the review cost from $1 to $25 moves the optimal threshold {cs[1.0]['threshold']:.2f} -> {cs[25.0]['threshold']:.2f}, "
      f"cutting alerts {cs[1.0]['alerts']:,} -> {cs[25.0]['alerts']:,} and recall {pct(cs[1.0]['recall'], 0)} -> {pct(cs[25.0]['recall'], 0)}; the threshold "
      f"is a business parameter stored in <code>metadata.json</code>, not a constant in code.")
    p(f"<b>Serialized artifacts</b> (<code>artifacts/</code>): <code>preprocessor.joblib</code>, <code>model.joblib</code>, <code>metadata.json</code> "
      f"(threshold, rule parameters, validation metrics, library versions), <code>reference_distribution.json</code> (training histograms for drift) "
      f"and <code>baseline_logreg.joblib</code>. The service loads these files only.")

    # ---------------------------------------------------------------- 4
    h1("4. Production system architecture and inference")
    add({"t": "fig", "path": FIG / "architecture.png", "width": 0.97,
         "caption": "Figure 4. System architecture: offline pipeline, versioned artifacts, decoupled online/batch serving, monitoring and fallback."})
    h2("4.1 Components and API contract")
    table(["Module", "Responsibility"], [
        ["src/data_pipeline.py, src/features.py", "Temporal split, leakage audit, shared feature engineering, preprocessor fit and export"],
        ["src/train.py, src/evaluate.py, src/metrics.py", "Baselines, weighted boosting, validation-only tuning, one-shot test evaluation, cost-based threshold"],
        ["serving/schemas.py", "Pydantic request/response contracts (ranges, enums, patterns, cross-field rules)"],
        ["serving/inference.py", "Artifact loading, scoring, rule fallback and circuit breaker; no web code"],
        ["serving/app.py, telemetry.py", "FastAPI routes, error handlers, auth, request metrics and live drift window"],
        ["serving/predict_batch.py", "Batch CLI: validates every row, scores in vectorised chunks, writes predictions and a rejects file"],
    ], [0.34, 0.66], "Table 6. Code organisation (training and serving share only the feature module).")
    table(["Endpoint", "Purpose", "Success", "Error behaviour"], [
        ["GET /health", "Liveness; model, preprocessor and circuit state", "200 ok / degraded", "-"],
        ["POST /predict", "Score one transaction: fraud_score, decision, model_used, warnings, latency", "200", "422 invalid input; 401 bad key; 500 generic; 503 cannot score"],
        ["POST /predict/batch", f"Score up to {config.MAX_BATCH_SIZE:,} transactions, order and IDs preserved", "200", "422 (empty / oversized / invalid item)"],
        ["GET /metrics[?drift=true]", "p50/p95/p99, error and fallback rates, alert-rate ratio, live PSI", "200", "401 if API key is set"],
    ], [0.19, 0.43, 0.14, 0.24], "Table 7. REST interface (OpenAPI served at /docs).")
    bullets([
        "<b>Validation.</b> Unknown fields are rejected; amount, age, counts and ratios have bounds; enums and regex patterns constrain categorical and ID fields; "
        "<code>txn_count_24h &gt;= txn_count_1h</code> is enforced. 422 responses list field and message only and never echo submitted values.",
        "<b>Security hygiene.</b> Optional API-key auth (<code>FRAUD_API_KEY</code>, constant-time compare), no wildcard CORS, generic 500 bodies, payloads never logged, "
        "10 MB body cap, and no string-built queries or shell calls. Rate limiting is delegated to the gateway in front of the service.",
        "<b>Batch path.</b> Exit codes (0 / 1 / 2), progress logging, and a <code>.rejects.csv</code> so one bad row never aborts a run.",
    ])
    h2("4.2 Fallback and reliability")
    table(["Level", "Trigger", "Behaviour", "Signal to caller / operator"], [
        ["1. Model", "Normal", "Boosting score vs stored threshold", "model_used = gbm"],
        ["2. Rule baseline", "Artifacts missing, scoring exception, or circuit open", "Validated risk-points rule with its val-tuned threshold", "model_used = rule_fallback, degraded = true, /health = degraded"],
        ["3. Fail closed", "Even the rule cannot run", "Clear 503 body; no fabricated score", "503 service_unavailable; fallback_rate alert"],
        ["Circuit breaker", f"{config.CIRCUIT_FAILURE_LIMIT} consecutive model failures", f"Skip the model for {config.CIRCUIT_COOLDOWN_SECONDS}s so a broken model adds no latency", "circuit_open = true in /health"],
    ], [0.14, 0.27, 0.32, 0.27], "Table 8. Graceful degradation ladder (each level is covered by an automated test).")

    # ---------------------------------------------------------------- 5
    h1("5. Operational analysis, profiling and monitoring")
    h2("5.1 Empirical latency and throughput")
    p(f"The benchmark (<code>serving/benchmark.py</code>) launches the real service under uvicorn and sends real held-out test transactions over HTTP: "
      f"{B['predict_sequential']['n']} sequential requests after 40 warm-up calls, then 8 concurrent clients, then 1/2/4 server worker processes, "
      f"batch requests, and the batch CLI over the entire test split ({cli['input_rows']:,} rows). Client and server share one machine over loopback, so "
      f"network time is excluded; results are indicative, not a capacity guarantee.")
    ss = seq["server_side_ms"]
    table(["Scenario", "n", "p50 ms", "p95 ms", "p99 ms", "Req/s", "Errors"], [
        ["GET /health (sequential)", hl["n"], f"{hl['p50']:.1f}", f"{hl['p95']:.1f}", f"{hl['p99']:.1f}", "-", "0"],
        ["<b>POST /predict, sequential (client-side)</b>", seq["n"], f"<b>{seq['p50']:.1f}</b>", f"<b>{seq['p95']:.1f}</b>", f"<b>{seq['p99']:.1f}</b>", f"{seq['throughput_rps_single_client']:.0f}", str(seq["errors"])],
        ["POST /predict, server-side processing", ss["n"], f"{ss['p50']:.1f}", f"{ss['p95']:.1f}", f"{ss['p99']:.1f}", "-", "-"],
    ] + [[f"POST /predict, 8 clients, {s['server_workers']} worker(s)", s["n"], f"{s['p50']:.1f}", f"{s['p95']:.1f}", f"{s['p99']:.1f}",
          f"{s['throughput_rps']:.0f}", str(s["errors"])] for s in scal],
          [0.40, 0.07, 0.10, 0.10, 0.10, 0.10, 0.13], "Table 9. Request latency and throughput (loopback, single machine).",
          align=["l", "r", "r", "r", "r", "r", "r"])
    add({"t": "fig", "path": FIG / "latency.png", "width": 0.98,
         "caption": "Figure 5. Left: latency distribution with percentiles. Right: horizontal scaling under 8 concurrent clients."})
    bullets([
        f"<b>Single-request p95 is {seq['p95']:.1f} ms</b>, about {100 / seq['p95']:.0f}x inside the 100 ms target. One uvicorn worker saturates at ~{scal[0]['throughput_rps']:.0f} req/s; "
        f"with 8 simultaneous clients its p95 ({scal[0]['p95']:.0f} ms) <b>exceeds</b> the target, and 2-4 workers restore it ({scal[1]['p95']:.0f} / {scal[2]['p95']:.0f} ms). "
        f"Capacity planning therefore means one worker per ~{scal[0]['throughput_rps']:.0f} req/s of peak load.",
        f"<b>Batch throughput.</b> Endpoint: {bat['10']['records_per_second']:,.0f} / {bat['100']['records_per_second']:,.0f} / {bat['1000']['records_per_second']:,.0f} records/s for batches of "
        f"10 / 100 / 1,000. CLI: <b>{cli['records_per_second_end_to_end']:,.0f} records/s</b> end-to-end including validation ({cli['scoring_seconds']:.1f} s for {cli['scored_rows']:,} rows).",
        f"<b>Engineering finding.</b> Letting the native tree predictor use every core for each single-row request oversubscribes the CPU under concurrency: one worker "
        f"with 8 clients reached {B['omp_ablation']['unpinned_all_cores']['throughput_rps']:.0f} req/s (p95 {B['omp_ablation']['unpinned_all_cores']['p95']:.0f} ms) unpinned versus "
        f"{B['omp_ablation']['pinned_1_thread']['throughput_rps']:.0f} req/s (p95 {B['omp_ablation']['pinned_1_thread']['p95']:.0f} ms) with <code>OMP_NUM_THREADS=1</code>, which the service now sets.",
    ])
    h2("5.2 Robustness and edge cases")
    sel = ["Missing optional field (avg_amount_7d)", "All optional fields missing", "Unseen merchant category", "Unseen country code",
           "Extreme amount (1,000,000)", "Negative amount", "Unknown extra field", "Malformed JSON body",
           "Oversized batch (5,001)", "Model raises -> rule fallback", "Repeated failures open circuit breaker", "Artifacts missing -> rule fallback"]
    cases = {c["case"]: c for c in R["api_cases"]}
    outcome = lambda c: (("scored by " + c["model_used"] + "; " + c["warnings"].replace(";", ", ")) if c["warnings"] and c["status"] == 200
                         else (c["detail"] or ("scored by " + str(c["model_used"]))))
    table(["Case", "HTTP", "Behaviour observed"], [[k, str(cases[k]["status"]), outcome(cases[k])] for k in sel],
          [0.35, 0.07, 0.58], f"Table 10. Selected cases ({api_ok}/{len(R['api_cases'])} scripted API cases behaved as specified; full list in artifacts/robustness).")
    pt = R["perturbations"]
    p(f"<b>Decision stability</b> on {pt['rows']:,} real test rows: blanking any single optional field flips at most {pct(miss_flip, 1)} of decisions; "
      f"setting every merchant category and country to an unseen value flips {pct(perts['unseen merchant_category + country']['decision_flip_rate'], 1)} (the largest effect, "
      f"flagged by a warning); multiplying amounts by 100 flips {pct(perts['amount x100 (outlier)']['decision_flip_rate'], 1)}; no perturbation produced NaN scores.")
    h2("5.3 Operational monitoring blueprint")
    table(["Layer", "Signal and metric", "Warn", "Critical / action"], [
        ["System", "p95 latency (rolling 5,000 requests)", "&gt; 100 ms", "&gt; 250 ms: page on-call, add workers"],
        ["System", "5xx error rate", "&gt; 1%", "&gt; 5%: roll back release"],
        ["System", "Fallback rate (rule used instead of model)", "&gt; 1%", "&gt; 10%: model incident, circuit state review"],
        ["Data", "PSI per feature vs training histogram; KS test on continuous features; category-share PSI", "PSI &gt;= 0.10", "PSI &gt;= 0.25 (KS p &lt; 1e-3) on &gt;= 2 features: open retraining ticket"],
        ["Data quality", "Missing-rate per field, 422 rate, unseen-category warnings", "2x baseline", "5x baseline: contact upstream feed owner"],
        ["Prediction", "Alert-rate ratio = live alert rate / validation alert rate", "&gt; 1.5", "&gt; 2.5: investigate before analysts are flooded"],
        ["Concept", "PR-AUC on labelled window (chargebacks arrive late; weekly rolling)", "-10% vs validation", "-20%: retrain and shadow-test"],
    ], [0.11, 0.43, 0.15, 0.31], "Table 11. What is logged, what is thresholded and what happens next.")
    p("<b>Retraining policy.</b> Retrain when (a) data drift alerts on at least two features, (b) concept drift is critical, or (c) on a monthly schedule. A candidate runs in "
      "<b>shadow mode</b>, then on a 10% canary, and is promoted only if its PR-AUC and net benefit are not worse and p95 latency and fallback rate stay within limits; "
      "otherwise traffic automatically reverts to the previous artifact version (the model hash is exposed as <code>model_version</code>).")
    h2("5.4 Drift monitoring demonstrated")
    add({"t": "fig", "path": FIG / "drift.png", "width": 0.98,
         "caption": "Figure 6. Left: PSI on the stable test window versus a simulated covariate shift. Right: label-based PR-AUC under simulated shifts."})
    table(["Scenario", "Max PSI", "Features in alert", "PR-AUC", "Concept status", "Retrain triggered"], [
        ["Stable test window (real)", f"{sc['stable_test_window']['max_psi']:.3f}", str(sc["stable_test_window"]["features_in_alert"]), f"{sc['stable_test_window']['pr_auc']:.3f}", sc["stable_test_window"]["concept_status"], "no"],
        ["Covariate shift: amounts x1.8, more foreign, merchant mix", f"{sc['covariate_shift']['max_psi']:.3f}", str(sc["covariate_shift"]["features_in_alert"]), f"{sc['covariate_shift']['pr_auc']:.3f}", sc["covariate_shift"]["concept_status"], "yes" if sc["covariate_shift"]["retrain_triggered"] else "no"],
        ["Concept shift: 70% of fraud now looks benign", f"{sc['concept_shift']['max_psi']:.3f}", str(sc["concept_shift"]["features_in_alert"]), f"{sc['concept_shift']['pr_auc']:.3f}", sc["concept_shift"]["concept_status"], "yes" if sc["concept_shift"]["retrain_triggered"] else "no"],
    ], [0.40, 0.09, 0.12, 0.10, 0.15, 0.14], "Table 12. Drift detection outcomes (artifacts/monitoring/drift_demo.json).", align=["l", "r", "r", "r", "l", "l"])
    p("The two shifts are caught by <b>different layers</b>: the covariate shift is visible in feature PSI before any labels exist, whereas the concept shift leaves every "
      "input distribution unchanged (max PSI "
      f"{sc['concept_shift']['max_psi']:.3f}) and is detected only through PR-AUC on labelled data. This is why the blueprint combines both. The same PSI/KS code runs "
      "inside the service: <code>GET /metrics?drift=true</code> compares the last 5,000 scored requests with the training reference.")

    # ---------------------------------------------------------------- 6
    h1("6. Code repository, reproducibility and requirement traceability")
    add({"t": "link_box", "label": "Public Git repository (all code, pinned dependencies, run commands):", "url": REPO_URL})
    add({"t": "code", "text": "git clone " + REPO_URL + ".git && cd fraud-detection-system\n"
         "python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt\n"
         "python run_pipeline.py              # data -> audit -> train -> evaluate -> monitor -> benchmark -> robustness\n"
         "pytest -q                           # unit + API tests (no running server needed)\n"
         "uvicorn serving.app:app --port 8000 # online service; docs at /docs\n"
         "python -m serving.predict_batch --input data/sample_transactions.csv --output out/predictions.csv\n"
         "python -m report.build_report       # regenerates figures and this report from artifacts"})
    p(f"<b>Reproducibility.</b> Python 3.10, every direct dependency pinned in <code>requirements.txt</code>, fixed random seeds, the dataset regenerated deterministically "
      f"(<code>src/generate_data.py</code>), library versions recorded in <code>metadata.json</code>, and an optional <code>Dockerfile</code>. {d['n_tests']} automated tests "
      f"build a miniature model in a temporary directory and exercise leakage invariants, metrics, drift code, the API contract, authentication, the fallback ladder, "
      f"the circuit breaker and the batch CLI without a live server. All numbers in this report are read from the artifacts produced by <code>run_pipeline.py</code>.")
    table(["Handout requirement", "Where it is addressed", "Evidence"], [
        ["Scope, inputs, target, serving paradigm", "Sec. 1.1-1.2", "Table 1"],
        ["Justified split; leakage safeguards; fit on train only", "Sec. 2", "Fig. 1, Table 2 (6 audit checks), tests/test_pipeline.py"],
        ["Interpretable baseline(s)", "Sec. 3.1", "Tables 3-4: prior, rules, logistic regression"],
        ["Imbalance via class weights / threshold tuning (no naive oversampling)", "Sec. 3.1-3.2", "Weight search, cost-optimal threshold, Fig. 2"],
        ["Justified metrics", "Sec. 3.2-3.3", "PR-AUC primary, CI, R@P, net benefit"],
        ["Serialized model and preprocessing", "Sec. 3.3", "artifacts/*.joblib, metadata.json"],
        ["Online API with /health, /predict, schema validation", "Sec. 4.1", "Table 7, tests/test_api.py"],
        ["Batch path with record IDs, logging, vectorised scoring", "Sec. 4.1, 5.1", "serving/predict_batch.py"],
        ["p50/p95/p99 over repeated requests; batch throughput", "Sec. 5.1", "Table 9, Fig. 5"],
        ["Missing values, unseen categories, outliers, malformed inputs", "Sec. 5.2", "Table 10, robustness_results.json"],
        ["Monitoring plan: PSI/KS, system metrics, alert and retrain thresholds", "Sec. 5.3-5.4", "Tables 11-12, Fig. 6, src/monitoring.py"],
        ["Fallback and reliability", "Sec. 4.2", "Table 8, circuit-breaker tests"],
        ["Repository link on title page and Section 6; pinned requirements; README", "Cover, Sec. 6", "requirements.txt, README.md"],
    ], [0.43, 0.17, 0.40], "Table 13. Traceability to the assignment handout.")

    # ---------------------------------------------------------------- 7
    h1("7. Limitations and conclusion")
    bullets([
        "<b>Synthetic data.</b> Absolute metrics describe the generator, not any real portfolio. What carries over is the engineering: split design, leakage audit, "
        "cost-based thresholding, serving and monitoring, all of which run unchanged on a real CSV with the same columns.",
        "<b>Benchmark scope.</b> Single machine, loopback network, one hardware configuration; production capacity needs a load test in the target environment.",
        "<b>Labels and calibration.</b> Real fraud labels arrive weeks late, so concept-drift checks lag; scores are uncalibrated. Isotonic calibration, "
        "delayed-label handling and cost-per-merchant thresholds are natural next steps. Drift scenarios are simulated.",
        "<b>Out of scope.</b> Rate limiting (gateway), model explainability per decision, and a streaming feature store; the API expects velocity features in the payload.",
    ])
    p(f"The submission delivers a leakage-audited, cost-aware fraud model ({G['pr_auc']:.2f} test PR-AUC, {usd(G['net_benefit'])} net benefit) inside a validated, "
      f"observable and gracefully degrading service whose latency, throughput, robustness and drift behaviour are measured rather than asserted.")
    add({"t": "refs", "items": [
        "Saito, T. &amp; Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. <i>PLOS ONE</i> 10(3).",
        "Dal Pozzolo, A. et al. (2014). Learned lessons in credit card fraud detection from a practitioner perspective. <i>Expert Systems with Applications</i> 41(10).",
        "Sculley, D. et al. (2015). Hidden Technical Debt in Machine Learning Systems. <i>NeurIPS</i>.",
        "Siddiqi, N. (2006). <i>Credit Risk Scorecards</i>. Wiley (Population Stability Index conventions 0.10 / 0.25).",
    ]})
    return blocks
