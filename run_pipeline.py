"""One-command reproduction: data -> leakage audit -> train -> evaluate -> monitor -> benchmark -> robustness -> report.

Usage:  python run_pipeline.py [--skip-benchmark] [--skip-report] [--regenerate-data]
Each step runs as a separate process; the first failure stops the run with a non-zero exit code.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src import config


def step(title: str, *module_args: str) -> None:
    print(f"\n=== {title} ===", flush=True)
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, "-m", *module_args], cwd=config.ROOT)
    if result.returncode != 0:
        print(f"FAILED: {title} (exit {result.returncode})", file=sys.stderr)
        sys.exit(result.returncode)
    print(f"--- done in {time.perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-benchmark", action="store_true", help="skip HTTP benchmark and robustness checks")
    ap.add_argument("--skip-report", action="store_true", help="skip figure and PDF/DOCX generation")
    ap.add_argument("--regenerate-data", action="store_true", help="rebuild the synthetic dataset even if it exists")
    args = ap.parse_args()

    if args.regenerate_data or not config.DATA_PATH.exists():
        step("1/8 Generate synthetic transactions", "src.generate_data")
    step("2/8 Temporal split, leakage audit, fit preprocessing on train", "src.data_pipeline")
    step("3/8 Baselines + class-weighted model (validation-only tuning)", "src.train")
    step("4/8 One-shot test evaluation", "src.evaluate")
    step("5/8 Drift monitoring demonstration", "src.monitoring")
    if not args.skip_benchmark:
        step("6/8 Latency / throughput benchmark (real HTTP)", "serving.benchmark")
        step("7/8 Robustness and fallback checks", "serving.robustness_check")
    if not args.skip_report:
        step("8/8 Figures + PDF/DOCX report", "report.build_report")
    print("\nPipeline complete. Run `pytest -q` for the test suite.")


if __name__ == "__main__":
    main()
