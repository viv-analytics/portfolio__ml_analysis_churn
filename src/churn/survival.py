"""Churn with dates: a discrete-time survival model on the Online Retail II data.

Every feature uses purchases before the prediction date only. Training outcomes
stop at the test date, so later training rows are censored instead of dropped.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from churn.config import RANDOM_SEED

KAGGLE_RETAIL = "mashlyn/online-retail-ii-uci"
PERIOD_DAYS, N_PERIODS = 30, 6
TRAIN_DATES = pd.date_range("2010-06-01", "2011-05-01", freq="MS")
TEST_DATE = pd.Timestamp("2011-06-01")
FEATURES = ["recency", "tenure", "orders_90", "orders_365", "spend_365", "mean_gap", "recency_ratio"]


def load_orders(path: Path | None = None) -> pd.DataFrame:
    """One row per customer and purchase day. Cancellations and rows without ID are dropped."""
    if path is None:
        import kagglehub

        path = next(Path(kagglehub.dataset_download(KAGGLE_RETAIL)).rglob("*.csv"))
    df = pd.read_csv(path, parse_dates=["InvoiceDate"], dtype={"Invoice": str}, encoding_errors="replace")
    df = df.dropna(subset=["Customer ID"]).drop_duplicates()
    df = df[~df["Invoice"].str.startswith("C") & (df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df.assign(customer=df["Customer ID"].astype(int), date=df["InvoiceDate"].dt.normalize(),
                   spend=df["Quantity"] * df["Price"])
    return df.groupby(["customer", "date"], as_index=False)["spend"].sum()


def snapshot(orders: pd.DataFrame, date: pd.Timestamp, observed_until: pd.Timestamp) -> pd.DataFrame:
    """Features before `date`, and the time to the next order as far as it is observed.

    `period` is the 30-day period of the next order (1 to 6), or the last fully
    observed period if there was none. `event` is 1 if an order was seen.
    """
    past = orders[(orders["date"] < date) & (orders["date"] >= date - pd.Timedelta(days=365))]
    first = orders[orders["date"] < date].groupby("customer")["date"].min()
    g = past.groupby("customer")
    d = pd.DataFrame({
        "recency": (date - g["date"].max()).dt.days,
        "orders_365": g.size(),
        "spend_365": np.log1p(g["spend"].sum()),
        "orders_90": past[past["date"] >= date - pd.Timedelta(days=90)].groupby("customer").size(),
    }).fillna({"orders_90": 0})
    d["tenure"] = (date - first.reindex(d.index)).dt.days
    d["mean_gap"] = (d["tenure"] - d["recency"]) / (d["orders_365"] - 1).where(d["orders_365"] > 1)
    d["mean_gap"] = d["mean_gap"].fillna(365)
    d["recency_ratio"] = (d["recency"] / d["mean_gap"].clip(lower=1)).clip(upper=20)

    future = orders[(orders["date"] >= date) & (orders["date"] < observed_until)]
    days = (future.groupby("customer")["date"].min() - date).dt.days.reindex(d.index)
    limit = min((observed_until - date).days // PERIOD_DAYS, N_PERIODS)
    period = days // PERIOD_DAYS + 1
    d["event"] = (period <= limit).astype(int)
    d["period"] = period.where(period <= limit, limit).astype(int)
    d["date"] = date
    return d.reset_index()


def person_period(d: pd.DataFrame) -> pd.DataFrame:
    """One row per customer and period at risk. The target is an order in that period."""
    long = d.loc[d.index.repeat(d["period"])].copy()
    long["t"] = long.groupby(level=0).cumcount() + 1
    long["order"] = ((long["t"] == long["period"]) & (long["event"] == 1)).astype(int)
    return long.reset_index(drop=True)


def hazard_models() -> dict:
    """Average curve, spline logistic hazard, and boosted hazard."""
    period = ("t", OneHotEncoder(), ["t"])
    return {
        "Average curve": make_pipeline(ColumnTransformer([period]), LogisticRegression(C=1e6)),
        "Spline logistic hazard": make_pipeline(
            ColumnTransformer([period, ("x", SplineTransformer(5, knots="quantile"), FEATURES)]),
            LogisticRegression(max_iter=5000),
        ),
        "Boosted hazard": LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=100,
            random_state=RANDOM_SEED, verbose=-1, n_jobs=2,
        ),
    }


def no_order_probability(model, d: pd.DataFrame) -> np.ndarray:
    """P(no order up to the end of period t), one column per period."""
    keep = np.ones(len(d))
    out = []
    for t in range(1, N_PERIODS + 1):
        keep = keep * (1 - model.predict_proba(d[FEATURES].assign(t=t)[[*FEATURES, "t"]])[:, 1])
        out.append(keep)
    return np.column_stack(out)


def no_order_observed(d: pd.DataFrame) -> np.ndarray:
    """1 if the customer has not ordered by the end of period t. Needs full follow-up."""
    t = np.arange(1, N_PERIODS + 1)
    return ((d["event"].to_numpy()[:, None] == 0) | (d["period"].to_numpy()[:, None] > t)).astype(int)
