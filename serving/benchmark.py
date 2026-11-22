"""Empirical performance profiling of the real HTTP service and the batch CLI.

Usage:  python -m serving.benchmark                 # starts its own uvicorn process
        python -m serving.benchmark --url http://127.0.0.1:8000   # profile an already-running server
Writes artifacts/benchmark/benchmark_results.json (raw latencies included for the report figure).
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import load_data, temporal_split

N_SEQUENTIAL, N_WARMUP = 600, 40
CONCURRENCY, PER_WORKER = 8, 100


def pct(values, q):
    return round(float(np.percentile(values, q)), 2)


def summarise(lat_ms) -> dict:
    return {"n": len(lat_ms), "mean": round(float(np.mean(lat_ms)), 2), "p50": pct(lat_ms, 50), "p95": pct(lat_ms, 95),
            "p99": pct(lat_ms, 99), "max": round(float(np.max(lat_ms)), 2)}


def payloads(n: int, seed=config.SEED) -> list[dict]:
    test = temporal_split(load_data())["test"].drop(columns=["_ts", "is_fraud"])
    rows = test.sample(n, random_state=seed)
    out = []
    for rec in rows.to_dict("records"):
        rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
        for k in ("customer_age", "txn_count_1h", "txn_count_24h"):
            if rec[k] is not None:
                rec[k] = int(rec[k])
        if rec["is_new_device"] is not None:
            rec["is_new_device"] = bool(rec["is_new_device"])
        out.append(rec)
    return out


def start_server(workers: int = 1, omp_threads: str | None = None):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, **({"OMP_NUM_THREADS": omp_threads} if omp_threads else {})}
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(port),
                             "--workers", str(workers), "--log-level", "warning"], cwd=config.ROOT, env=env)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return proc, url
        except httpx.HTTPError:
            time.sleep(0.2)
    proc.terminate()
    raise RuntimeError("server did not start")


def timed_post(client: httpx.Client, url: str, body) -> tuple[float, int, float | None]:
    t0 = time.perf_counter()
    r = client.post(url, json=body)
    ms = (time.perf_counter() - t0) * 1000
    server = r.headers.get("x-process-time-ms")
    return ms, r.status_code, float(server) if server else None


def load_test(url: str, load: list[dict], clients: int) -> dict:
    def worker(chunk):
        with httpx.Client(timeout=30) as c:
            return [timed_post(c, f"{url}/predict", p) for p in chunk]

    chunks = [load[i::clients] for i in range(clients)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(clients) as ex:
        res = [r for part in ex.map(worker, chunks) for r in part]
    wall = time.perf_counter() - t0
    errors = sum(r[1] != 200 for r in res)
    return {**summarise([r[0] for r in res]), "clients": clients, "errors": errors,
            "error_rate": round(errors / len(res), 4), "throughput_rps": round(len(res) / wall, 1)}


def worker_scaling(data: list[dict]) -> list[dict]:
    """Same closed-loop load (8 clients) against 1, 2 and 4 uvicorn worker processes."""
    out = []
    for w in (1, 2, 4):
        proc, url = start_server(w)
        try:
            with httpx.Client(timeout=10) as c:
                for p in data[:60]:
                    c.post(f"{url}/predict", json=p)
            out.append({"server_workers": w, **load_test(url, data[N_SEQUENTIAL:], CONCURRENCY)})
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    return out


def omp_ablation(data: list[dict]) -> dict:
    """Why the service pins OMP_NUM_THREADS=1: one worker, 8 clients, with and without the pin."""
    out = {}
    for label, threads in (("pinned_1_thread", "1"), ("unpinned_all_cores", str(os.cpu_count()))):
        proc, url = start_server(1, threads)
        try:
            with httpx.Client(timeout=30) as c:
                for p in data[:40]:
                    c.post(f"{url}/predict", json=p)
            out[label] = load_test(url, data[N_SEQUENTIAL:], CONCURRENCY)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
    return out


def run_benchmark(url: str) -> dict:
    data = payloads(N_SEQUENTIAL + CONCURRENCY * PER_WORKER)
    results: dict = {"environment": {"python": sys.version.split()[0], "platform": sys.platform,
                                     "note": "Single uvicorn worker, localhost loopback, same machine as the client."}}

    with httpx.Client(timeout=10) as c:
        for p in data[:N_WARMUP]:
            c.post(f"{url}/predict", json=p)
        health_lat = []
        for _ in range(200):
            t0 = time.perf_counter()
            c.get(f"{url}/health")
            health_lat.append((time.perf_counter() - t0) * 1000)
        seq = [timed_post(c, f"{url}/predict", p) for p in data[:N_SEQUENTIAL]]
    client_ms = [s[0] for s in seq]
    results["health"] = summarise(health_lat)
    results["predict_sequential"] = {**summarise(client_ms), "errors": sum(s[1] != 200 for s in seq),
                                     "server_side_ms": summarise([s[2] for s in seq if s[2] is not None]),
                                     "throughput_rps_single_client": round(len(seq) / (sum(client_ms) / 1000), 1)}
    results["latency_samples_ms"] = [round(x, 2) for x in client_ms]

    results["predict_concurrent"] = load_test(url, data[N_SEQUENTIAL:], CONCURRENCY)

    batch = {}
    with httpx.Client(timeout=60) as c:
        for size in (10, 100, 1000):
            body = {"transactions": (data * 3)[:size]}
            runs = []
            for _ in range(5):
                t0 = time.perf_counter()
                r = c.post(f"{url}/predict/batch", json=body)
                runs.append(time.perf_counter() - t0)
                assert r.status_code == 200
            med = statistics.median(runs)
            batch[str(size)] = {"median_ms": round(med * 1000, 1), "ms_per_record": round(med * 1000 / size, 3),
                                "records_per_second": round(size / med, 1)}
        results["batch_endpoint"] = batch
        results["server_metrics_after_run"] = c.get(f"{url}/metrics?drift=true").json()
    return results


def run_batch_cli_benchmark() -> dict:
    from serving import predict_batch

    test = temporal_split(load_data())["test"].drop(columns=["_ts", "is_fraud"])
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "test_input.csv", Path(tmp) / "preds.csv"
        test.to_csv(inp, index=False)
        return predict_batch.run(inp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--out", type=Path, default=config.ARTIFACT_DIR / "benchmark" / "benchmark_results.json")
    args = ap.parse_args()
    proc = None
    url = args.url
    if not url:
        proc, url = start_server()
    try:
        results = run_benchmark(url)
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=10)
    if not args.url:
        extra = payloads(N_SEQUENTIAL + CONCURRENCY * PER_WORKER)
        results["worker_scaling"] = worker_scaling(extra)
        results["omp_ablation"] = omp_ablation(extra)
    results["batch_cli"] = run_batch_cli_benchmark()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    seq, con = results["predict_sequential"], results["predict_concurrent"]
    print(f"/predict sequential: p50 {seq['p50']} ms | p95 {seq['p95']} ms | p99 {seq['p99']} ms | errors {seq['errors']}")
    print(f"/predict {con['clients']} clients: p95 {con['p95']} ms | {con['throughput_rps']} req/s | errors {con['errors']}")
    for s in results.get("worker_scaling", []):
        print(f"  server workers={s['server_workers']}: p95 {s['p95']} ms | {s['throughput_rps']} req/s")
    print(f"batch endpoint (1000): {results['batch_endpoint']['1000']['records_per_second']} rec/s | "
          f"batch CLI: {results['batch_cli']['records_per_second_end_to_end']} rec/s end-to-end")


if __name__ == "__main__":
    main()
