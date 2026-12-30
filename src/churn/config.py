"""Central configuration: paths, constants, column taxonomy."""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]  # ml_analysis_churn/
DATA_RAW = ROOT / "data" / "raw"
FIGURES_DIR = ROOT / "outputs" / "figures"
RESULTS_DIR = ROOT / "outputs" / "results"

RAW_FILE = DATA_RAW / "ecommerce_churn.xlsx"

# Ensure output dirs exist at import time
for _dir in (DATA_RAW, FIGURES_DIR, RESULTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ── Validation ───────────────────────────────────────────────────────────────
RANDOM_SEED = 42
OUTER_FOLDS = 5
N_REPEATS = 5        # 25 outer test folds per model
N_CANDIDATES = 8     # hyperparameter candidates per outer fold

# ── Economics of a retention offer (illustrative, not from the data) ─────────
CUSTOMER_VALUE = 100   # value of keeping one customer who would have left
OFFER_COST = 5         # cost of contacting one customer
SUCCESS_RATE = 0.20    # share of leavers who stay because of the offer

# ── Target ───────────────────────────────────────────────────────────────────
TARGET = "Churn"

# ── Column Taxonomy ──────────────────────────────────────────────────────────
NUMERIC_COLS = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
    "CityTier",   # ordinal (1=metro, 2=mid, 3=smaller city) — treated as numeric
]

CATEGORICAL_COLS = [
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
]

# Binary flag — passed through without encoding
BINARY_COLS = ["Complain"]

ALL_FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS + BINARY_COLS

# ── Kaggle Dataset ────────────────────────────────────────────────────────────
KAGGLE_DATASET = "ankitverma2010/ecommerce-customer-churn-analysis-and-prediction"
KAGGLE_FILENAME = "E Commerce Dataset.xlsx"
