"""Data acquisition, loading, validation, and removal of repeated customers."""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from churn.config import (
    ALL_FEATURE_COLS,
    KAGGLE_DATASET,
    KAGGLE_FILENAME,
    RAW_FILE,
    TARGET,
)

ID_COL = "CustomerID"

# Differences between a customer and their copy in the second half of the file.
# These four hold for every single pair, so they identify the copy beyond doubt.
COPY_SHIFT = {"Tenure": 1, "WarehouseToHome": 1, "HourSpendOnApp": 1, "CashbackAmount": 25}
COPY_IDENTICAL = [TARGET, "Complain", "Gender", "CityTier", "MaritalStatus", "SatisfactionScore"]


def download_dataset() -> Path:
    """Download the dataset with kagglehub and copy the xlsx to data/raw/."""
    import kagglehub

    download_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    src = download_path / KAGGLE_FILENAME
    if not src.exists():
        matches = list(download_path.rglob("*.xlsx"))
        if not matches:
            raise FileNotFoundError(f"Could not find xlsx in download path: {download_path}")
        src = matches[0]

    RAW_FILE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, RAW_FILE)
    return RAW_FILE


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the 'E Comm' sheet and merge payment labels that mean the same method."""
    file = path or RAW_FILE
    if not file.exists():
        raise FileNotFoundError(f"Raw data not found at {file}. Run download_dataset() first.")
    df = pd.read_excel(file, sheet_name="E Comm")
    df["PreferredPaymentMode"] = df["PreferredPaymentMode"].replace(
        {"CC": "Credit Card", "Cash on Delivery": "COD"}
    )
    return df


def validate_schema(df: pd.DataFrame) -> None:
    """Raise if a column is missing or the target is not binary."""
    missing = [c for c in [*ALL_FEATURE_COLS, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")
    values = set(df[TARGET].dropna().unique())
    if not values.issubset({0, 1}):
        raise ValueError(f"Target has unexpected values: {values}")


def compare_halves(df: pd.DataFrame) -> pd.DataFrame:
    """Compare row i with row i + n/2, column by column.

    Returns, per column, the share of pairs that agree exactly and, for numeric
    columns, the most common difference and the share of pairs that show it.
    Pairs with a missing value on either side are left out of the shares.
    """
    half = len(df) // 2
    first = df.iloc[:half].reset_index(drop=True)
    second = df.iloc[half : 2 * half].reset_index(drop=True)
    rows = []
    for col in [c for c in df.columns if c != ID_COL]:
        known = first[col].notna() & second[col].notna()
        a, b = first.loc[known, col], second.loc[known, col]
        row = {"column": col, "pairs": int(known.sum()), "identical": float((a == b).mean())}
        if pd.api.types.is_numeric_dtype(df[col]):
            diff = (b - a).round(6)
            row["common_shift"] = float(diff.mode().iloc[0])
            row["share_with_shift"] = float((diff == row["common_shift"]).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("column")


def has_shifted_copy(df: pd.DataFrame) -> bool:
    """True if the second half of the file is the first half with shifted values."""
    if len(df) < 2 or len(df) % 2:
        return False
    half = len(df) // 2
    first = df.iloc[:half].reset_index(drop=True)
    second = df.iloc[half:].reset_index(drop=True)
    if not all((first[c] == second[c]).all() for c in COPY_IDENTICAL):
        return False
    for col, shift in COPY_SHIFT.items():
        diff = (second[col] - first[col]).dropna()
        if diff.empty or not np.allclose(diff, shift):
            return False
    return True


def one_row_per_customer(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the shifted copy, then records that repeat in every column but the ID.

    Two real customers could share all 19 values, so this may drop a few genuine
    records. That costs a little data, whereas keeping them can leak labels.
    """
    if has_shifted_copy(df):
        df = df.iloc[: len(df) // 2]
    columns = [c for c in df.columns if c != ID_COL]
    return df.drop_duplicates(subset=columns).reset_index(drop=True)


def customer_groups(df: pd.DataFrame) -> np.ndarray:
    """Group id per row of the raw file, shared by all records of one customer."""
    if not has_shifted_copy(df):
        raise ValueError("No shifted copy found, so the pairs are not defined.")
    first = df.iloc[: len(df) // 2].drop(columns=ID_COL)
    ids = first.astype(object).fillna("missing").groupby(list(first.columns)).ngroup().to_numpy()
    return np.concatenate([ids, ids])


def get_feature_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into the feature matrix X and the target y."""
    return df[ALL_FEATURE_COLS].copy(), df[TARGET].astype(int).copy()
