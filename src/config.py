"""Central configuration shared by training, evaluation, serving and reporting."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "transactions.csv"
SAMPLE_PATH = ROOT / "data" / "sample_transactions.csv"
ARTIFACT_DIR = ROOT / "artifacts"

SEED = 42

# Dataset generation
N_CUSTOMERS = 3000
N_DAYS = 120
START_DATE = "2026-07-01"
TARGET_FRAUD_RATE = 0.009

# Temporal split: chronological cutoffs by row fraction of the time-sorted data
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15  # test = remainder (0.15)

# Business cost model (USD)
REVIEW_COST = 5.0  # analyst review per alert (TP or FP); a missed fraud costs its amount

# Feature groups (derived columns are created by src.features.engineer_features)
NUMERIC_FEATURES = [
    "amount", "log_amount", "customer_age", "account_age_days", "balance_before",
    "avg_amount_7d", "txn_count_1h", "txn_count_24h", "minutes_since_last_txn",
    "hour", "is_night", "amount_to_avg7d", "amount_to_balance", "is_foreign", "is_new_device",
]
CATEGORICAL_FEATURES = ["transaction_type", "merchant_category", "channel", "payment_method", "country"]
TARGET = "is_fraud"
TIME_COL = "timestamp"
ID_COL = "transaction_id"

# Serving
MAX_BATCH_SIZE = 5000
CIRCUIT_FAILURE_LIMIT = 5
CIRCUIT_COOLDOWN_SECONDS = 30
