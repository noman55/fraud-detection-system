"""Pydantic request/response contracts for the fraud scoring service."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.config import MAX_BATCH_SIZE

_ID = r"^[A-Za-z0-9_\-]+$"


class Transaction(BaseModel):
    """One transaction to score. Optional fields may be null (the train-fitted imputer fills them and a
    warning is returned); unknown extra fields are rejected."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {
            "transaction_id": "txn_000001", "timestamp": "2026-10-28T02:14:00Z", "customer_id": "cust_00042",
            "amount": 640.0, "transaction_type": "purchase", "merchant_category": "electronics",
            "channel": "desktop", "payment_method": "credit_card", "country": "NG", "home_country": "US",
            "customer_age": 41, "account_age_days": 820, "balance_before": 2400.0, "avg_amount_7d": 58.2,
            "txn_count_1h": 3, "txn_count_24h": 4, "minutes_since_last_txn": 6.5, "is_new_device": True}},
    )

    transaction_id: str = Field(min_length=1, max_length=64, pattern=_ID)
    timestamp: datetime
    customer_id: str = Field(min_length=1, max_length=64, pattern=_ID)
    amount: float = Field(gt=0, le=1_000_000, allow_inf_nan=False)
    transaction_type: Literal["purchase", "payment", "transfer", "withdrawal"]
    merchant_category: str = Field(min_length=2, max_length=40, pattern=r"^[a-z_]+$")
    channel: Literal["mobile", "desktop", "pos", "tablet", "atm"]
    payment_method: Literal["credit_card", "debit_card", "wallet", "bank_transfer"]
    country: str = Field(pattern=r"^[A-Z]{2}$")
    home_country: str = Field(pattern=r"^[A-Z]{2}$")

    customer_age: Optional[int] = Field(default=None, ge=18, le=120)
    account_age_days: Optional[float] = Field(default=None, ge=0, le=40_000, allow_inf_nan=False)
    balance_before: Optional[float] = Field(default=None, ge=0, le=100_000_000, allow_inf_nan=False)
    avg_amount_7d: Optional[float] = Field(default=None, ge=0, le=10_000_000, allow_inf_nan=False)
    txn_count_1h: Optional[int] = Field(default=None, ge=0, le=1_000)
    txn_count_24h: Optional[int] = Field(default=None, ge=0, le=10_000)
    minutes_since_last_txn: Optional[float] = Field(default=None, ge=0, le=525_600, allow_inf_nan=False)
    is_new_device: Optional[bool] = None

    @model_validator(mode="after")
    def _counts_consistent(self):
        if self.txn_count_1h is not None and self.txn_count_24h is not None and self.txn_count_24h < self.txn_count_1h:
            raise ValueError("txn_count_24h must be >= txn_count_1h")
        return self


class Prediction(BaseModel):
    transaction_id: str
    fraud_score: float = Field(ge=0, le=1, description="Uncalibrated fraud score; alert when >= decision_threshold")
    is_fraud: bool
    decision_threshold: float
    model_used: Literal["gbm", "rule_fallback"]
    degraded: bool
    warnings: list[str] = []
    model_version: str


class PredictionResponse(Prediction):
    latency_ms: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class BatchResponse(BaseModel):
    count: int
    degraded: bool
    latency_ms: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    preprocessor_loaded: bool
    circuit_open: bool
    model_version: str
    uptime_seconds: float
