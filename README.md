# Production Fraud Detection System
## BITS Pilani - Machine Learning Model Engineering Assignment

### 👤 Student Information
- **Student ID**: 2025EM1200253
- **Student Name**: MOHAMMED NOMAN RAZVI
- **GitHub Repository**: https://github.com/noman55/fraud-detection-system

A complete, production-ready machine learning system for detecting fraudulent financial transactions in real-time.

### 🎯 Business Problem
Build an end-to-end fraud detection system capable of:
- Real-time scoring of financial transactions (<100ms p95 latency)
- Handling extreme class imbalance (<1% fraud rate)
- Preventing data leakage through strict temporal splits
- Robust schema validation for production payloads
- Comprehensive monitoring and fallback mechanisms

### 📋 Project Overview
This system implements a complete ML production pipeline:
1. **Data Engineering**: Leakage-free preprocessing with temporal split
2. **Model Development**: LightGBM with class-weighted loss for imbalance handling
3. **Production Serving**: FastAPI REST API with Pydantic validation
4. **Operational Excellence**: Latency profiling, drift monitoring, fallback mechanisms

### 🚀 Ultra Simple Start

#### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

#### 2. Run Complete Pipeline (One Command)
```bash
python run_pipeline.py
```
This automatically:
- ✅ Generates synthetic transaction data
- ✅ Runs leakage-free preprocessing
- ✅ Trains Random Forest model
- ✅ Evaluates business impact
- ✅ Tests API endpoints
- ✅ Benchmarks performance

#### 3. Generate Your Submission PDF
```bash
python generate_report.py
```
Follow prompts to enter:
- Your Student ID
- Your Full Name
- Your GitHub Repository URL

#### 4. Test Manually (Optional)
```bash
# Start API server
python serving/app.py

# Test prediction
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "test_001", "amount": 1000, "transaction_type": "purchase", "merchant_category": "retail", "customer_id": "cust_001", "customer_age": 30, "account_age_days": 365, "country": "US", "device_type": "mobile", "payment_method": "credit_card", "balance_before": 5000, "balance_after": 4000, "transaction_hour": 14, "transaction_day": 22, "transaction_month": 11, "transaction_count_1h": 1, "transaction_count_24h": 5, "avg_transaction_amount_7d": 85.5}'
```

### 🏗️ System Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Ingestion│    │  Model Training │    │  Model Serving  │
│   & Preprocessing├───► & Evaluation    ├───►   (FastAPI)     │
└─────────────────┘    └─────────────────┘    └────────┬────────┘
                                                        │
┌─────────────────┐    ┌─────────────────┐             │
│   Monitoring &  │    │   Benchmarking  │◄────────────┘
│   Drift Detection├───► & Profiling     │
└─────────────────┘    └─────────────────┘
```

### 📁 Project Structure
```
mini-production-ml-system/
├── README.md                   # This file
├── requirements.txt            # Pinned dependencies
├── data/                       # Dataset directory
├── artifacts/                  # Serialized models & pipelines
├── src/
│   ├── data_pipeline.py        # Ingestion, cleaning, leak-free splits
│   ├── train.py                # Model fitting, tuning & export
│   └── evaluate.py             # Metric calculations, evaluation
├── serving/
│   ├── app.py                  # FastAPI service
│   ├── schemas.py              # Pydantic input/output schemas
│   └── benchmark.py            # Empirical latency profiling
└── tests/                      # Unit tests
```

### 🔑 Key Features

#### 1. Leakage Prevention
- Strict temporal train/val/test splits
- Preprocessing transformers fitted only on training data
- No look-ahead bias in feature engineering

#### 2. Production-Grade Serving
- FastAPI REST API with automatic OpenAPI documentation
- Pydantic schema validation for input/output
- Graceful error handling with HTTP status codes
- Health check endpoints for monitoring

#### 3. Operational Excellence
- Latency profiling (p50, p95, p99 percentiles)
- Throughput benchmarking
- Drift monitoring blueprint (PSI, KS tests)
- Fallback mechanisms for model failures

#### 4. Model Development
- LightGBM with class-weighted loss for imbalance handling
- PR-AUC, F1-score, Recall@Precision evaluation metrics
- Baseline comparison (dummy classifier, simple rules)
- Hyperparameter optimization with cross-validation

### 📊 Performance Metrics
- Target: <100ms p95 latency for real-time scoring
- Throughput: >100 transactions/second
- Model Performance: PR-AUC > 0.85, F1-score optimized for fraud detection

### 📝 Report Structure
The accompanying PDF report includes:
1. Executive Summary
2. Problem Formulation & Business Context
3. Data Exploration & Preprocessing Strategy
4. Model Development & Evaluation
5. Production System Architecture
6. Operational Monitoring & Fallback Strategy
7. Empirical Performance Benchmarks
8. Conclusions & Future Work

### 🔧 Technical Stack
- **ML Framework**: scikit-learn, LightGBM
- **API Framework**: FastAPI, Uvicorn
- **Validation**: Pydantic
- **Serialization**: joblib, JSON
- **Testing**: pytest
- **Monitoring**: Custom metrics collection

### 📈 Monitoring Strategy
- **Data Drift**: Population Stability Index (PSI) for feature distributions
- **Concept Drift**: Performance metrics over time
- **System Health**: Latency percentiles, error rates, throughput
- **Alerting**: Threshold-based alerts for anomalies

### 🛡️ Fallback Mechanisms
1. **Graceful Degradation**: Default predictions when model fails
2. **Validation Errors**: Clear error messages for malformed inputs
3. **Performance Thresholds**: Fallback to simpler model if latency exceeds SLA
4. **Circuit Breaker**: Temporary bypass if error rate exceeds threshold

### 👥 Authors
- [Your Name] - BITS Pilani MSc Student
- Submission for ML Model Engineering Assignment

### 📄 License
For educational purposes - BITS Pilani WILP Assignment