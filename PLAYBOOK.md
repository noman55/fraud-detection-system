# Simple Playbook: Fraud Detection System

## 🎯 What We Built
A complete production ML system for detecting fraudulent financial transactions in real-time.

## 📋 Quick Steps to Run Everything

### Step 1: Setup Environment
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Run Complete Pipeline (One Command)
```bash
python run_pipeline.py
```
This automatically runs all 6 steps:
1. ✅ Data Generation & Preprocessing
2. ✅ Model Training  
3. ✅ Model Evaluation
4. ✅ API Server Start
5. ✅ API Testing
6. ✅ Performance Benchmarking

### Step 3: Generate Final PDF Report
1. Update `REPORT_TEMPLATE.md` with your:
   - Student ID
   - Full Name
   - GitHub Repository URL

2. Convert to PDF:
   ```bash
   # Install pandoc if needed
   # brew install pandoc  # macOS
   
   pandoc REPORT_TEMPLATE.md -o MLME_Assignment_[StudentID]_[Name].pdf
   ```

### Step 4: Test Manually (Optional)
```bash
# Start API server
python serving/app.py

# In another terminal, test API
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"transaction_id": "test_001", "amount": 1000, "transaction_type": "purchase", "merchant_category": "retail", "customer_id": "cust_001", "customer_age": 30, "account_age_days": 365, "country": "US", "device_type": "mobile", "payment_method": "credit_card", "balance_before": 5000, "balance_after": 4000, "transaction_hour": 14, "transaction_day": 22, "transaction_month": 11, "transaction_count_1h": 1, "transaction_count_24h": 5, "avg_transaction_amount_7d": 85.5}'
```

## 📁 What Gets Created
After running the pipeline, you get:

### Artifacts Directory (`artifacts/`)
```
artifacts/
├── data_pipeline/           # Preprocessing artifacts
├── model/                   # Trained model & metrics
├── evaluation/             # Performance analysis
├── benchmark/             # API performance tests
└── tests/                  # Test results
```

### Key Files for Submission:
1. `MLME_Assignment_[StudentID]_[Name].pdf` - Main report
2. GitHub Repository - Complete code
3. `artifacts/evaluation/evaluation_summary.md` - Model performance
4. `artifacts/benchmark/performance_summary.html` - API benchmarks

## 🔧 Troubleshooting

### Common Issues:
1. **Port 8000 in use?** Change port in `serving/app.py`
2. **Missing dependencies?** Run `pip install -r requirements.txt`
3. **Memory issues?** Reduce `n_samples` in `src/data_pipeline.py`

### Quick Fixes:
```bash
# Kill processes on port 8000
lsof -ti:8000 | xargs kill -9

# Clear artifacts and re-run
rm -rf artifacts/
python run_pipeline.py
```

## 🎓 What to Submit
1. **Single PDF file**: `MLME_Assignment_[StudentID]_[Name].pdf`
2. **GitHub Repository Link**: In PDF and LMS
3. **Ensure repository is public** with all code

## ⏱️ Total Time Required
- First run: ~5-10 minutes (includes model training)
- Subsequent runs: ~2-3 minutes
- Report generation: ~2 minutes

## 🆘 Need Help?
Check:
- `FINAL_INSTRUCTIONS.md` - Detailed submission guide
- `README.md` - Comprehensive documentation
- Console output during pipeline run

---

**🎉 You're ready! Just run `python run_pipeline.py` and update the template!**