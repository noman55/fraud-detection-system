# Production Fraud Detection System

**BITS Pilani WILP | MSc ML Model Engineering | Graded Assignment 1: Design & Build a Mini Production ML System**
Student: MOHAMMED NOMAN RAZVI (2025EM1200253) | Use case: Option B, financial transaction fraud detection (<1% fraud)

An end-to-end, reproducible ML system: leakage-free data pipeline, class-weighted gradient boosting with validated
baselines, a FastAPI scoring service plus a batch CLI, empirical latency/throughput profiling, robustness checks, and an
implemented drift-monitoring blueprint. The submission report (`MLME_Assignment_2025EM1200253_MOHAMMED_NOMAN_RAZVI.pdf`)
is generated from this repository's artifacts, so every number in it is reproducible.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate        # Python 3.10
pip install -r requirements.txt                           # all direct dependencies are pinned

python run_pipeline.py          # data -> audit -> train -> evaluate -> monitor -> benchmark -> robustness -> report
pytest                          # 47 unit/API tests; no running server needed
```

`run_pipeline.py` flags: `--skip-benchmark`, `--skip-report`, `--regenerate-data`. The committed `artifacts/` directory lets
you serve immediately without retraining.

### Online scoring (REST)

```bash
uvicorn serving.app:app --port 8000          # interactive docs: http://127.0.0.1:8000/docs
# optional auth: FRAUD_API_KEY=secret uvicorn serving.app:app  ->  send header  X-API-Key: secret
```

```bash
curl -s http://127.0.0.1:8000/health

curl -s -X POST http://127.0.0.1:8000/predict -H 'Content-Type: application/json' -d '{
  "transaction_id": "txn_000001", "timestamp": "2026-10-28T02:14:00Z", "customer_id": "cust_00042",
  "amount": 640.0, "transaction_type": "purchase", "merchant_category": "electronics",
  "channel": "desktop", "payment_method": "credit_card", "country": "NG", "home_country": "US",
  "customer_age": 41, "account_age_days": 820, "balance_before": 2400.0, "avg_amount_7d": 58.2,
  "txn_count_1h": 3, "txn_count_24h": 4, "minutes_since_last_txn": 6.5, "is_new_device": true}'
```

Response: `fraud_score`, `is_fraud`, `decision_threshold`, `model_used` (`gbm` or `rule_fallback`), `degraded`,
`warnings` (missing fields, unseen categories, clipped outliers), `model_version`, `latency_ms`.

| Endpoint | Purpose | Errors |
|---|---|---|
| `GET /health` | liveness, model/preprocessor/circuit state | - |
| `POST /predict` | score one transaction | 422 invalid payload, 401 bad key, 500 generic, 503 cannot score |
| `POST /predict/batch` | up to 5,000 transactions, order preserved | 422 |
| `GET /metrics[?drift=true]` | latency percentiles, error/fallback rates, live PSI | 401 if key set |

### Batch scoring (CLI)

```bash
python -m serving.predict_batch --input data/sample_transactions.csv --output out/predictions.csv
```

Validates every row with the API schema, scores in vectorised chunks, keeps `transaction_id`, logs progress to stderr, writes
`out/predictions.rejects.csv` for invalid rows. Exit codes: 0 ok, 1 nothing scored, 2 unusable input file.

## Repository layout

```
requirements.txt        pinned dependencies           run_pipeline.py   one-command reproduction
data/                   generated dataset (gitignored) + sample_transactions.csv
artifacts/              serialized preprocessor + model + metadata + evaluation/benchmark/monitoring outputs
src/
  generate_data.py      documented synthetic generator (bursty fraud, hard negatives, 25% stealth fraud)
  features.py           shared feature engineering + preprocessor (used by training AND serving)
  data_pipeline.py      temporal split, 6-check leakage audit, fit preprocessing on train only
  train.py              baselines, class-weighted boosting, validation-only tuning, cost-based threshold, export
  evaluate.py           one-shot test evaluation, bootstrap CIs, segments, cost sensitivity
  metrics.py            PR-AUC, Recall@Precision, net-benefit threshold search
  monitoring.py         PSI, KS, category PSI, alert rules, drift/concept-shift demo
serving/
  app.py schemas.py     FastAPI service + Pydantic contracts
  inference.py          artifact loading, scoring, rule fallback, circuit breaker
  telemetry.py          rolling latency/error/fallback stats + live drift window
  predict_batch.py      batch CLI            benchmark.py   HTTP latency/throughput profiling
  robustness_check.py   missing / unseen / outlier / malformed-input behaviour
tests/                  pytest suite (builds a miniature model in a temp dir)
report/                 figure + PDF/DOCX generation from artifacts
```

## Design decisions in brief

- **Leakage control.** Strict timestamp cut-offs (70/15/15); velocity features use only earlier events; preprocessing is
  fitted on train only; hyper-parameters **and** the decision threshold are chosen on validation; the test split is evaluated
  once. `artifacts/data_pipeline/leakage_audit.json` records six automated checks and the run aborts if one fails.
- **Imbalance.** Class-weighted loss (weight mode searched: none / sqrt / balanced) plus cost-based threshold tuning; no oversampling.
- **Metrics.** PR-AUC primary (with bootstrap CI), Recall@Precision, F1/F1-macro at the operating point, and net benefit in dollars
  (`prevented fraud amount - $5 x alerts`).
- **Fallback ladder.** model -> validated rule baseline (`degraded=true`) -> 503; a circuit breaker skips a failing model for 30 s.
- **Security hygiene.** `extra="forbid"` schemas with bounds/enums/patterns, 422 bodies never echo input, optional API key with
  constant-time compare, generic 500s, no payload logging, 10 MB body cap. Rate limiting belongs at the gateway.
- **Concurrency.** The service pins `OMP_NUM_THREADS=1`; scale with `uvicorn --workers N` (measured ablation in the report).

## Docker (optional)

```bash
docker build -t fraud-api . && docker run -p 8000:8000 -e FRAUD_API_KEY=secret fraud-api
```

## Using real data

Provide a CSV with the columns of `data/sample_transactions.csv` plus `is_fraud`, set `DATA_PATH` in `src/config.py`, and run
`python run_pipeline.py`. Nothing else changes.

## Limitations

The dataset is synthetic (documented generator), the benchmark is single-machine over loopback, scores are uncalibrated, and
the drift scenarios are simulated. See Section 7 of the report.
