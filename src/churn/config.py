"""Central configuration: paths, constants, column taxonomy."""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]  # ml_analysis_churn/
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "outputs" / "figures"

RAW_FILE = DATA_RAW / "ecommerce_churn.xlsx"

# Ensure output dirs exist at import time
for _dir in (DATA_RAW, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ── Splits ───────────────────────────────────────────────────────────────────
RANDOM_SEED = 42
TEST_SIZE = 0.20    # 20% held-out test
CAL_SIZE = 0.125    # 12.5% of remaining 80% ≈ 10% of total

# ── Modelling ────────────────────────────────────────────────────────────────
CV_FOLDS = 5
N_ITER_SEARCH = 50  # RandomizedSearchCV iterations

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
