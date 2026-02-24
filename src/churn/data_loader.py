"""Data acquisition, loading, validation, and stratified splitting."""

import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import (
    ALL_FEATURE_COLS,
    CAL_SIZE,
    KAGGLE_DATASET,
    KAGGLE_FILENAME,
    RANDOM_SEED,
    RAW_FILE,
    TARGET,
    TEST_SIZE,
)


def download_dataset() -> Path:
    """Download dataset from Kaggle via kagglehub and copy xlsx to data/raw/.

    Requires Kaggle credentials configured (~/.kaggle/kaggle.json or env vars).
    Returns path to the copied xlsx file.
    """
    import kagglehub

    download_path = kagglehub.dataset_download(KAGGLE_DATASET)
    src = Path(download_path) / KAGGLE_FILENAME
    if not src.exists():
        # Search recursively in case subdirectory structure varies
        matches = list(Path(download_path).rglob("*.xlsx"))
        if not matches:
            raise FileNotFoundError(
                f"Could not find xlsx in download path: {download_path}"
            )
        src = matches[0]

    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, RAW_FILE)
    print(f"Dataset copied to: {RAW_FILE}")
    return RAW_FILE


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the raw xlsx file into a DataFrame.

    Uses the 'E Commerce Sheet' tab which contains the actual data.
    """
    file = path or RAW_FILE
    if not file.exists():
        raise FileNotFoundError(
            f"Raw data not found at {file}. Run download_dataset() first."
        )
    df = pd.read_excel(file, sheet_name="E Comm")

    # Normalise PreferredPaymentMode: source data has inconsistent labels
    # 'CC' → 'Credit Card' (abbreviation of the same method)
    # 'Cash on Delivery' → 'COD' (full name vs abbreviation)
    df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace(
        {"CC": "Credit Card", "Cash on Delivery": "COD"}
    )

    print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Assert expected columns are present and target is binary."""
    required = ALL_FEATURE_COLS + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    unique_targets = df[TARGET].dropna().unique()
    if not set(unique_targets).issubset({0, 1}):
        raise ValueError(f"Target has unexpected values: {unique_targets}")

    print(f"Schema valid. Target distribution:\n{df[TARGET].value_counts()}")


def get_feature_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split DataFrame into feature matrix X and target y."""
    X = df[ALL_FEATURE_COLS].copy()
    y = df[TARGET].copy()
    return X, y


def make_splits(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """3-way stratified split: 70% train / 10% calibration / 20% test.

    Process:
      1. Split off 20% test (stratified).
      2. From remaining 80%, split off 12.5% for calibration → ≈10% of total.

    Returns
    -------
    X_train, X_cal, X_test, y_train, y_cal, y_test
    """
    # Step 1 — hold out test set
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    # Step 2 — split calibration from remaining train+val
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_trainval,
        y_trainval,
        test_size=CAL_SIZE,
        stratify=y_trainval,
        random_state=RANDOM_SEED,
    )

    print(
        f"Split sizes — train: {len(X_train)}, cal: {len(X_cal)}, test: {len(X_test)}"
    )
    print(
        f"Churn rate  — train: {y_train.mean():.3f}, "
        f"cal: {y_cal.mean():.3f}, test: {y_test.mean():.3f}"
    )
    assert len(X_train) + len(X_cal) + len(X_test) == len(X), "Split sizes don't add up"

    return X_train, X_cal, X_test, y_train, y_cal, y_test
