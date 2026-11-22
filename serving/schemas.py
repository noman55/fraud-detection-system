"""
Pydantic schemas for Fraud Detection API
Ensures robust input validation and clear output contracts
"""
from pydantic import BaseModel, Field, validator, ConfigDict
from typing import Optional, List, Dict, Any
from datetime import datetime
import re


class Transaction(BaseModel):
    """Schema for a single transaction."""
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": "txn_123456",
                "amount": 150.75,
                "transaction_type": "purchase",
                "merchant_category": "retail",
                "customer_id": "cust_7890",
                "customer_age": 35,
                "account_age_days": 365,
                "country": "US",
                "device_type": "mobile",
                "payment_method": "credit_card",
                "balance_before": 5000.0,
                "balance_after": 4849.25,
                "transaction_hour": 14,
                "transaction_day": 22,
                "transaction_month": 11,
                "transaction_count_1h": 1,
                "transaction_count_24h": 5,
                "avg_transaction_amount_7d": 85.50,
                "transaction_time": "2026-11-22T14:30:00Z"
            }
        }
    )
    
    # Transaction identification
    transaction_id: str = Field(
        ...,
        description="Unique transaction identifier",
        min_length=1,
        max_length=100
    )
    
    # Financial details
    amount: float = Field(
        ...,
        description="Transaction amount in dollars",
        gt=0,
        le=1000000  # Max $1M transaction
    )
    
    transaction_type: str = Field(
        ...,
        description="Type of transaction",
        pattern="^(purchase|transfer|withdrawal|payment)$"
    )
    
    merchant_category: str = Field(
        ...,
        description="Merchant category code",
        min_length=2,
        max_length=50
    )
    
    # Customer information
    customer_id: str = Field(
        ...,
        description="Unique customer identifier",
        min_length=1,
        max_length=50
    )
    
    customer_age: int = Field(
        ...,
        description="Customer age in years",
        ge=18,
        le=120
    )
    
    account_age_days: int = Field(
        ...,
        description="Account age in days",
        ge=0,
        le=36500  # ~100 years
    )
    
    # Location and device
    country: str = Field(
        ...,
        description="Two-letter country code (ISO 3166-1 alpha-2)",
        pattern="^[A-Z]{2}$"
    )
    
    device_type: str = Field(
        ...,
        description="Device used for transaction",
        pattern="^(mobile|desktop|tablet)$"
    )
    
    payment_method: str = Field(
        ...,
        description="Payment method used",
        pattern="^(credit_card|debit_card|bank_transfer)$"
    )
    
    # Account balances
    balance_before: float = Field(
        ...,
        description="Account balance before transaction",
        ge=0,
        le=10000000  # Max $10M balance
    )
    
    balance_after: float = Field(
        ...,
        description="Account balance after transaction",
        ge=0,
        le=10000000
    )
    
    # Time-based features
    transaction_hour: int = Field(
        ...,
        description="Hour of transaction (0-23)",
        ge=0,
        le=23
    )
    
    transaction_day: int = Field(
        ...,
        description="Day of month",
        ge=1,
        le=31
    )
    
    transaction_month: int = Field(
        ...,
        description="Month of year",
        ge=1,
        le=12
    )
    
    # Behavioral features
    transaction_count_1h: int = Field(
        ...,
        description="Number of transactions in last hour",
        ge=0,
        le=100
    )
    
    transaction_count_24h: int = Field(
        ...,
        description="Number of transactions in last 24 hours",
        ge=0,
        le=1000
    )
    
    avg_transaction_amount_7d: float = Field(
        ...,
        description="Average transaction amount over last 7 days",
        ge=0,
        le=1000000
    )
    
    transaction_time: datetime = Field(
        default_factory=datetime.now,
        description="Timestamp of transaction"
    )
    
    @validator('balance_after')
    def validate_balance_consistency(cls, v, values):
        """Validate that balance_after is consistent with amount and balance_before."""
        amount = values.get('amount')
        balance_before = values.get('balance_before')
        
        if amount is not None and balance_before is not None:
            expected_balance = balance_before - amount
            # Allow small floating point differences
            if abs(v - expected_balance) > 0.01:
                raise ValueError(
                    f"balance_after ({v}) doesn't match balance_before ({balance_before}) "
                    f"- amount ({amount}) = {expected_balance}"
                )
        return v
    
    @validator('amount')
    def validate_amount_precision(cls, v):
        """Validate amount precision."""
        if v < 0.01:
            raise ValueError("Amount must be at least $0.01")
        # Round to 2 decimal places (cents)
        return round(v, 2)


class PredictionResponse(BaseModel):
    """Schema for prediction response."""
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transaction_id": "txn_123456",
                "is_fraud": False,
                "fraud_probability": 0.1234,
                "confidence": 0.8766,
                "processing_time_ms": 45.23,
                "timestamp": "2026-11-22T14:30:00.123456Z",
                "metadata": {
                    "model_version": "1.0",
                    "threshold_used": 0.5,
                    "features_engineered": ["amount", "transaction_hour", "balance_before"]
                },
                "explanations": {
                    "top_features": [
                        {"feature": "amount", "importance": 0.35, "value": 150.75},
                        {"feature": "transaction_hour", "importance": 0.22, "value": 14},
                        {"feature": "balance_before", "importance": 0.18, "value": 5000.0}
                    ],
                    "risk_factors": ["Large transaction amount", "Unusual hour"]
                }
            }
        }
    )
    
    transaction_id: str = Field(
        ...,
        description="Transaction ID from request"
    )
    
    is_fraud: bool = Field(
        ...,
        description="Binary prediction (True = fraud)"
    )
    
    fraud_probability: float = Field(
        ...,
        description="Probability of fraud (0 to 1)",
        ge=0,
        le=1
    )
    
    confidence: float = Field(
        ...,
        description="Confidence in prediction (0 to 1)",
        ge=0,
        le=1
    )
    
    processing_time_ms: float = Field(
        ...,
        description="Processing time in milliseconds",
        gt=0
    )
    
    timestamp: datetime = Field(
        ...,
        description="Time when prediction was made"
    )
    
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional metadata about the prediction"
    )
    
    explanations: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Model explanations and feature contributions"
    )


class BatchPredictionRequest(BaseModel):
    """Schema for batch prediction requests."""
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "transactions": [
                    {
                        "transaction_id": "txn_123456",
                        "amount": 150.75,
                        "transaction_type": "purchase",
                        "merchant_category": "retail",
                        "customer_id": "cust_7890",
                        "customer_age": 35,
                        "account_age_days": 365,
                        "country": "US",
                        "device_type": "mobile",
                        "payment_method": "credit_card",
                        "balance_before": 5000.0,
                        "balance_after": 4849.25,
                        "transaction_hour": 14,
                        "transaction_day": 22,
                        "transaction_month": 11,
                        "transaction_count_1h": 1,
                        "transaction_count_24h": 5,
                        "avg_transaction_amount_7d": 85.50,
                        "transaction_time": "2026-11-22T14:30:00Z"
                    },
                    {
                        "transaction_id": "txn_789012",
                        "amount": 2500.00,
                        "transaction_type": "transfer",
                        "merchant_category": "other",
                        "customer_id": "cust_3456",
                        "customer_age": 42,
                        "account_age_days": 730,
                        "country": "UK",
                        "device_type": "desktop",
                        "payment_method": "bank_transfer",
                        "balance_before": 10000.0,
                        "balance_after": 7500.0,
                        "transaction_hour": 23,
                        "transaction_day": 21,
                        "transaction_month": 11,
                        "transaction_count_1h": 0,
                        "transaction_count_24h": 2,
                        "avg_transaction_amount_7d": 500.00,
                        "transaction_time": "2026-11-21T23:45:00Z"
                    }
                ]
            }
        }
    )
    
    transactions: List[Transaction] = Field(
        ...,
        description="List of transactions to predict",
        min_length=1,
        max_length=1000  # Reasonable batch size limit
    )


class HealthResponse(BaseModel):
    """Schema for health check response."""
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "preprocessor_loaded": True,
                "uptime_days": 5.25,
                "request_count": 12345,
                "error_rate": 0.0012,
                "latency_ms": {
                    "p50": 45.6,
                    "p95": 89.2,
                    "p99": 120.5
                },
                "timestamp": "2026-11-22T14:30:00.123456Z"
            }
        }
    )
    
    status: str = Field(
        ...,
        description="System status",
        pattern="^(healthy|degraded|unhealthy)$"
    )
    
    model_loaded: bool = Field(
        ...,
        description="Whether the ML model is loaded"
    )
    
    preprocessor_loaded: bool = Field(
        ...,
        description="Whether the preprocessing pipeline is loaded"
    )
    
    uptime_days: float = Field(
        ...,
        description="System uptime in days",
        ge=0
    )
    
    request_count: int = Field(
        ...,
        description="Total number of requests processed",
        ge=0
    )
    
    error_rate: float = Field(
        ...,
        description="Error rate (errors/total requests)",
        ge=0,
        le=1
    )
    
    latency_ms: Dict[str, float] = Field(
        ...,
        description="Latency percentiles in milliseconds"
    )
    
    timestamp: datetime = Field(
        ...,
        description="Time when health check was performed"
    )


class ErrorResponse(BaseModel):
    """Schema for error responses."""
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "error": "Validation Error",
                "detail": "Amount must be greater than 0",
                "transaction_id": "txn_123456",
                "timestamp": "2026-11-22T14:30:00.123456Z"
            }
        }
    )
    
    error: str = Field(
        ...,
        description="Error type"
    )
    
    detail: str = Field(
        ...,
        description="Error details"
    )
    
    transaction_id: Optional[str] = Field(
        default=None,
        description="Transaction ID if available"
    )
    
    timestamp: datetime = Field(
        default_factory=datetime.now,
        description="Time when error occurred"
    )