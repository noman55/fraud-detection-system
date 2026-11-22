"""FastAPI fraud-scoring service.

Run:   uvicorn serving.app:app --port 8000        (from the repository root)
Auth:  set FRAUD_API_KEY to require an `X-API-Key` header on scoring/metrics endpoints.
Status codes: 200 OK | 401 bad key | 413 body too large | 422 invalid payload | 500 internal | 503 cannot score
"""
from __future__ import annotations

import os

# One OpenMP thread per scoring call: parallelism comes from concurrent requests / workers. Without this,
# every single-row predict spawns a thread pool and concurrent requests oversubscribe the CPU.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import logging
import secrets
import time

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.inference import Predictor, ServiceUnavailable
from serving.schemas import (BatchRequest, BatchResponse, HealthResponse, Prediction, PredictionResponse,
                             Transaction)
from serving.telemetry import Telemetry

log = logging.getLogger("fraud.api")
MAX_BODY_BYTES = 10 * 1024 * 1024


def records_to_frame(transactions: list[Transaction]) -> pd.DataFrame:
    df = pd.DataFrame([t.model_dump() for t in transactions])
    df["is_new_device"] = df["is_new_device"].map(lambda v: np.nan if v is None else float(v))
    return df


def create_app(artifact_dir=None) -> FastAPI:
    predictor = Predictor(artifact_dir)
    telemetry = Telemetry(predictor.reference, predictor.validation_alert_rate)
    started = time.time()
    app = FastAPI(title="Fraud Scoring API", version="1.0.0",
                  description="Real-time card-transaction fraud scoring with validated inputs and graceful degradation.")
    app.state.predictor, app.state.telemetry = predictor, telemetry

    def require_key(x_api_key: str | None = Header(default=None)):
        expected = os.environ.get("FRAUD_API_KEY")
        if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    @app.middleware("http")
    async def instrument(request: Request, call_next):
        t0 = time.perf_counter()
        if int(request.headers.get("content-length") or 0) > MAX_BODY_BYTES:
            response = JSONResponse({"error": "payload_too_large"}, status_code=413)
        else:
            try:
                response = await call_next(request)
            except Exception:
                telemetry.record_request((time.perf_counter() - t0) * 1000, 500)
                raise  # the catch-all handler below turns this into a generic 500
        ms = (time.perf_counter() - t0) * 1000
        response.headers["X-Process-Time-Ms"] = f"{ms:.2f}"
        telemetry.record_request(ms, response.status_code)
        log.info("%s %s -> %s in %.1fms", request.method, request.url.path, response.status_code, ms)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        details = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]} for e in exc.errors()]
        return JSONResponse({"error": "validation_error", "details": details[:20]}, status_code=422)

    @app.exception_handler(ServiceUnavailable)
    async def unavailable(_: Request, exc: ServiceUnavailable):
        return JSONResponse({"error": "service_unavailable", "message": str(exc)}, status_code=503)

    @app.exception_handler(Exception)
    async def unexpected(_: Request, exc: Exception):
        log.error("unhandled %s", type(exc).__name__)  # never echo internals or payloads to clients
        return JSONResponse({"error": "internal_error"}, status_code=500)

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health():
        ok = predictor.model_loaded and not predictor.circuit_open
        return HealthResponse(
            status="ok" if ok else "degraded", model_loaded=predictor.model is not None,
            preprocessor_loaded=predictor.preprocessor is not None, circuit_open=predictor.circuit_open,
            model_version=predictor.model_version, uptime_seconds=round(time.time() - started, 1))

    @app.get("/metrics", tags=["ops"], dependencies=[Depends(require_key)])
    def metrics(drift: bool = False):
        return telemetry.snapshot(include_drift=drift)

    @app.post("/predict", response_model=PredictionResponse, tags=["scoring"], dependencies=[Depends(require_key)])
    def predict(tx: Transaction):
        t0 = time.perf_counter()
        preds, feats = predictor.predict_frame(records_to_frame([tx]))
        telemetry.record_predictions(preds, feats)
        row = preds.iloc[0].to_dict()
        return PredictionResponse(transaction_id=tx.transaction_id, latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                                  **{**row, "is_fraud": bool(row["is_fraud"]), "degraded": bool(row["degraded"])})

    @app.post("/predict/batch", response_model=BatchResponse, tags=["scoring"], dependencies=[Depends(require_key)])
    def predict_batch(batch: BatchRequest):
        t0 = time.perf_counter()
        preds, feats = predictor.predict_frame(records_to_frame(batch.transactions))
        telemetry.record_predictions(preds, feats)
        items = [Prediction(transaction_id=t.transaction_id, **{**r, "is_fraud": bool(r["is_fraud"]),
                                                                 "degraded": bool(r["degraded"])})
                 for t, r in zip(batch.transactions, preds.to_dict("records"))]
        return BatchResponse(count=len(items), degraded=bool(preds["degraded"].any()),
                             latency_ms=round((time.perf_counter() - t0) * 1000, 2), predictions=items)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("serving.app:app", host="127.0.0.1", port=8000)
