"""Tests on synthetic data. They need no download."""

import numpy as np
import pandas as pd
import pytest

from churn import data_loader as dl
from churn import evaluation as ev
from churn import survival as sv
from churn import uplift
from churn.config import CATEGORICAL_COLS, RESULTS_DIR, ROOT
from churn.models import build_model, outer_splits


def make_customers(n=400, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 30, n).astype(float)
    df = pd.DataFrame({
        "CustomerID": np.arange(n), "Tenure": tenure, "WarehouseToHome": rng.integers(5, 40, n).astype(float),
        "HourSpendOnApp": rng.integers(0, 5, n).astype(float), "NumberOfDeviceRegistered": rng.integers(1, 6, n),
        "SatisfactionScore": rng.integers(1, 6, n), "NumberOfAddress": rng.integers(1, 10, n),
        "OrderAmountHikeFromlastYear": rng.integers(11, 26, n), "CouponUsed": rng.integers(0, 10, n),
        "OrderCount": rng.integers(1, 10, n), "DaySinceLastOrder": rng.integers(0, 20, n),
        "CashbackAmount": rng.normal(170, 40, n).round(2), "CityTier": rng.integers(1, 4, n),
        "PreferredLoginDevice": rng.choice(["Phone", "Computer"], n), "PreferredPaymentMode": rng.choice(["COD", "UPI"], n),
        "Gender": rng.choice(["Male", "Female"], n), "PreferedOrderCat": rng.choice(["Mobile", "Fashion"], n),
        "MaritalStatus": rng.choice(["Single", "Married"], n), "Complain": rng.integers(0, 2, n),
    })
    df["Churn"] = (rng.random(n) < np.where(tenure < 5, 0.6, 0.05)).astype(int)
    df.loc[::17, "Tenure"] = np.nan
    return df


def with_copy(df):
    copy = df.copy()
    for col, shift in dl.COPY_SHIFT.items():
        copy[col] = copy[col] + shift
    copy["CustomerID"] += len(df)
    return pd.concat([df, copy], ignore_index=True)


def test_copy_is_found_and_removed():
    df = make_customers()
    raw = with_copy(df)
    assert not raw.drop(columns="CustomerID").duplicated().any()  # invisible to the usual check
    assert dl.has_shifted_copy(raw)
    assert len(dl.one_row_per_customer(raw)) == len(df)


def test_ordinary_data_is_left_alone():
    df = make_customers()
    assert not dl.has_shifted_copy(df)
    assert len(dl.one_row_per_customer(df)) == len(df)


def test_copies_share_a_group():
    groups = dl.customer_groups(with_copy(make_customers()))
    assert (groups[:400] == groups[400:]).all()


@pytest.mark.parametrize("name", ["Spline logistic", "XGBoost", "CatBoost"])
def test_models_accept_missing_values_and_new_categories(name):
    X, y = dl.get_feature_target(make_customers())
    params = {} if name == "Spline logistic" else {"iterations": 20} if name == "CatBoost" else {"n_estimators": 20}
    model = build_model(name, **params).fit(X, y)
    X = X.copy()
    X.loc[0, CATEGORICAL_COLS] = "never seen"
    p = model.predict_proba(X)[:, 1]
    assert ((p >= 0) & (p <= 1)).all()


def test_outer_splits_are_identical_between_calls():
    X, y = dl.get_feature_target(make_customers())
    a, b = list(outer_splits(X, y)), list(outer_splits(X, y))
    assert len(a) == 25 and all((s[1] == t[1]).all() for s, t in zip(a, b))


def test_corrected_interval_is_wider_than_the_naive_one():
    v = np.random.default_rng(0).normal(0.9, 0.02, 25)
    mean, low, high = ev.corrected_interval(v)
    assert low < mean < high
    assert (high - low) / 2 > 2 * v.std(ddof=1) / 5


def test_calibration_line_recovers_the_truth():
    rng = np.random.default_rng(1)
    z = rng.normal(-1, 1.5, 40000)
    y = rng.random(40000) < 1 / (1 + np.exp(-z))
    assert ev.calibration_line(y, 1 / (1 + np.exp(-z))) == pytest.approx((0, 1), abs=0.05)
    assert ev.calibration_line(y, 1 / (1 + np.exp(-2 * z)))[1] == pytest.approx(0.5, abs=0.05)


def test_profit_threshold_is_optimal_for_calibrated_probabilities():
    rng = np.random.default_rng(2)
    p = rng.random(200000)
    y = (rng.random(200000) < p).astype(int)
    t = ev.profit_threshold(value=100, cost=5, success=0.2)
    assert t == pytest.approx(0.25)
    best = max(np.linspace(0.05, 0.6, 12), key=lambda s: ev.profit(y, p, s, 100, 5, 0.2))
    assert best == pytest.approx(t, abs=0.051)


def test_autoc_is_positive_for_the_true_ranking_and_zero_for_noise():
    rng = np.random.default_rng(3)
    effect = rng.random(20000)
    dr = effect + rng.normal(0, 1, 20000)
    assert uplift.autoc(effect, dr) > 0.2
    assert abs(uplift.autoc(rng.random(20000), dr)) < 0.05


def test_snapshot_uses_only_the_past_and_censors_the_future():
    day = pd.Timestamp
    orders = pd.DataFrame({
        "customer": [1, 1, 2, 3], "spend": [10.0, 99.0, 5.0, 7.0],
        "date": [day("2011-01-10"), day("2011-02-10"), day("2011-01-05"), day("2011-02-20")],
    })
    d = sv.snapshot(orders, day("2011-02-01"), day("2011-05-05")).set_index("customer")
    assert list(d.index) == [1, 2]                       # customer 3 is not known yet
    assert d.loc[1, "orders_365"] == 1                   # the later order is not a feature
    assert (d.loc[1, "event"], d.loc[1, "period"]) == (1, 1)
    assert (d.loc[2, "event"], d.loc[2, "period"]) == (0, 3)  # censored after three full periods
    long = sv.person_period(d.reset_index())
    assert len(long) == 4 and long["order"].sum() == 1


def test_venn_abers_range_contains_the_calibrated_probability():
    rng = np.random.default_rng(4)
    true = rng.beta(1, 4, 3000)
    oof = pd.DataFrame({"fold": np.arange(3000) % 5, "y": (rng.random(3000) < true).astype(int),
                        "prob": np.sqrt(true)})     # right order, wrong level
    va = ev.venn_abers(oof)
    assert (va.low <= va.calibrated + 1e-9).all() and (va.calibrated <= va.high + 1e-9).all()
    assert abs(va.calibrated.mean() - oof.y.mean()) < 0.01 < abs(oof.prob.mean() - oof.y.mean())


def test_contact_list_follows_the_threshold():
    ranges = pd.DataFrame({"row": [0, 1, 2], "prob": [0.1, 0.9, 0.26], "low": [0.05, 0.8, 0.2], "high": [0.15, 0.95, 0.3]})
    t = ev.contact_list(ranges, value=100, cost=5, success=0.2)  # threshold 0.25
    assert t["row"].tolist() == [1, 2, 0]
    assert t["contact"].tolist() == [True, True, False]
    assert t["open"].tolist() == [False, True, False]
    assert np.allclose(t["gain"], [13, 0.2, -3])
    assert not ev.contact_list(ranges, value=100, cost=5, success=0.04)["contact"].any()


def test_demo_reproduces_the_published_decision():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = testing.AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    assert not app.exception
    published = pd.read_csv(RESULTS_DIR / "decision.csv", index_col=0).loc["CatBoost"]
    shown = {m.label: m.value for m in app.metric}
    assert shown["Customers to contact"] == f"{published['contacted']:.0%}"
    assert shown["Profit per 1'000 customers"] == f"{published['profit']:,.0f}".replace(",", "'")
    app.slider(key="success").set_value(4).run()  # 4% of 100 is less than the cost of 5
    assert not app.exception and app.metric[0].value == "0%"
    assert "no contact" in app.warning[0].value.lower()
