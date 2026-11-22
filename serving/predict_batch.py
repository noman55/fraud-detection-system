"""Batch scoring CLI: validated, vectorised, logged, record-ID preserving.

Usage:
  python -m serving.predict_batch --input data/sample_transactions.csv --output predictions.csv

* Every row is validated with the same Pydantic schema as the API; invalid rows are written to
  `<output>.rejects.csv` with a reason instead of aborting the run.
* Valid rows are scored in vectorised chunks; output keeps `transaction_id`.
* Exit code 0 on success, 2 when the input file is unusable, 1 when no row could be scored.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from serving.inference import Predictor
from serving.schemas import Transaction

log = logging.getLogger("fraud.batch")
CHUNK = 50_000
REQUIRED = [n for n, f in Transaction.model_fields.items() if f.is_required()]


def run(input_path: Path, output_path: Path, artifact_dir=None) -> dict:
    t0 = time.perf_counter()
    try:
        raw = pd.read_csv(input_path)
    except Exception as exc:
        log.error("cannot read %s: %s", input_path, type(exc).__name__)
        raise SystemExit(2)
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        log.error("input is missing required columns: %s", missing)
        raise SystemExit(2)
    raw = raw[[c for c in Transaction.model_fields if c in raw.columns]]
    records = raw.astype(object).where(raw.notna(), None).to_dict("records")

    valid_idx, rejects = [], []
    for i, rec in enumerate(records):
        try:
            Transaction.model_validate(rec)
            valid_idx.append(i)
        except ValidationError as exc:
            e = exc.errors()[0]
            rejects.append({"row": i, "transaction_id": rec.get("transaction_id"),
                            "reason": f"{'.'.join(map(str, e['loc']))}: {e['msg']}"})
    t_validated = time.perf_counter()

    predictor = Predictor(artifact_dir)
    frames = []
    good = raw.iloc[valid_idx].reset_index(drop=True)
    for start in range(0, len(good), CHUNK):
        chunk = good.iloc[start:start + CHUNK]
        preds, _ = predictor.predict_frame(chunk)
        frames.append(pd.concat([chunk[["transaction_id"]], preds.drop(columns=["warnings"]),
                                 preds["warnings"].map("|".join).rename("warnings")], axis=1))
        log.info("scored %d/%d rows", min(start + CHUNK, len(good)), len(good))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    if rejects:
        pd.DataFrame(rejects).to_csv(output_path.with_suffix(".rejects.csv"), index=False)

    elapsed = time.perf_counter() - t0
    scoring_s = time.perf_counter() - t_validated
    summary = {
        "input_rows": len(raw), "scored_rows": len(out), "rejected_rows": len(rejects),
        "flagged_rows": int(out["is_fraud"].sum()) if len(out) else 0,
        "degraded": bool(out["degraded"].any()) if len(out) else None,
        "elapsed_seconds": round(elapsed, 3), "scoring_seconds": round(scoring_s, 3),
        "records_per_second_end_to_end": round(len(raw) / elapsed, 1) if elapsed else None,
        "records_per_second_scoring_only": round(len(out) / scoring_s, 1) if scoring_s else None,
    }
    log.info("done: %s", json.dumps(summary))
    if not len(out):
        raise SystemExit(1)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--artifacts", type=Path, default=None)
    ap.add_argument("--summary-json", type=Path, default=None, help="optionally write the run summary here")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
    summary = run(args.input, args.output, args.artifacts)
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
