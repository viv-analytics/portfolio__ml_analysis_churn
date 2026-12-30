"""Demo: whom is it worth contacting, and what does it earn?

    uv sync --extra app
    uv run streamlit run streamlit_app.py

It uses the stored out-of-fold predictions, so it needs no download and no training.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from churn import evaluation as ev  # noqa: E402
from churn.config import CUSTOMER_VALUE, OFFER_COST, RESULTS_DIR, SUCCESS_RATE  # noqa: E402

INK, BLUE, ORANGE, GREY = "#27304F", "#4C5FD5", "#D96C2C", "#9AA1B5"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 12,
})
MODELS = {"CatBoost": "oof_catboost", "XGBoost": "oof_xgboost", "Logistic regression": "oof_logistic_regression"}

st.set_page_config(page_title="Contact decision", layout="wide")


def number(x: float) -> str:
    return f"{x:,.0f}".replace(",", "'").replace("-", "−")


@st.cache_data(show_spinner="Load the predictions")
def predictions(model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    oof = pd.read_csv(RESULTS_DIR / f"{MODELS[model]}.csv.gz")
    return oof, ev.venn_abers(oof[oof["fold"] < 5].reset_index(drop=True))


def style(ax, **labels):
    ax.axhline(0, color=GREY, lw=1)
    ax.yaxis.set_major_formatter(lambda v, _: number(v))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set(**labels)


st.title("Whom is it worth contacting?")
st.caption("2'536 customers of a public Kaggle dataset. Value, cost and success rate are assumptions, because the dataset has no offers.")
left, right = st.columns([1, 2], gap="large")

with left:
    value = st.slider("Value of a customer who stays", 10, 500, CUSTOMER_VALUE, 10, key="value")
    cost = st.slider("Cost of one contact", 1, 50, OFFER_COST, key="cost")
    success = st.slider("Leavers who stay because of the contact, in %", 1, 60, round(100 * SUCCESS_RATE), key="success") / 100
    model = st.selectbox("Model", list(MODELS))
    st.caption("The success rate matters most, and only an experiment can measure it.")

money = dict(value=value, cost=cost, success=success)
oof, ranges = predictions(model)
threshold = ev.profit_threshold(**money)
result = ev.decision_table(oof, threshold, **money).iloc[0]
plan = ev.contact_list(ranges, **money)
everyone = ev.profit(oof["y"], oof["prob"], 0, **money)

with right:
    a, b, c = st.columns(3)
    a.metric("Customers to contact", f"{result['contacted']:.0%}")
    b.metric("Leavers reached", f"{result['recall']:.0%}")
    c.metric("Profit per 1'000 customers", number(result["profit"]))
    if threshold >= 1:
        st.warning(f"No contact pays off. Even a certain leaver brings {success:.0%} × {value} = {success * value:.1f}, "
                   f"and a contact costs {cost}.")
    else:
        st.markdown(f"Contact a customer if the predicted risk is at least **{threshold:.0%}** "
                    f"(cost {cost} ÷ value {value} ÷ success rate {success:.0%}). "
                    f"Contacting everyone would bring {number(everyone)} per 1'000 customers.")

    by_threshold, by_success = st.columns(2)  # below each other on a phone
    fig, ax = plt.subplots(figsize=(5, 3.6))
    grid = np.linspace(0.01, 0.99, 50)
    ax.plot(grid, [ev.profit(oof["y"], oof["prob"], t, **money) for t in grid], color=BLUE, lw=2)
    if threshold < 1:
        ax.axvline(threshold, color=ORANGE, ls="--")
    style(ax, title="Profit by contact threshold", xlabel="Contact from this risk on", ylabel="Per 1'000 customers")
    by_threshold.pyplot(fig, width="stretch")

    fig, ax = plt.subplots(figsize=(5, 3.6))
    rates = np.linspace(0.01, 0.6, 40)
    ax.plot(rates, [ev.profit(oof["y"], oof["prob"], ev.profit_threshold(value, cost, s), value, cost, s) for s in rates], color=BLUE, lw=2)
    ax.plot(success, result["profit"], "o", color=ORANGE, ms=9)
    style(ax, title="Profit by success rate", xlabel="Leavers who stay because of the contact", ylabel="Per 1'000 customers")
    by_success.pyplot(fig, width="stretch")

st.subheader("Contact list")
chosen, open_cases = int(plan["contact"].sum()), int(plan["open"].sum())
st.markdown(f"{number(chosen)} of {number(len(plan))} customers. For {number(open_cases)} customers the threshold lies inside the "
            "range of the risk, so the data does not settle the decision.")
only_open = st.checkbox("Show only the open cases")
shown = plan[plan["open"]] if only_open else plan[plan["contact"]]
st.dataframe(
    pd.DataFrame({
        "Customer": shown["row"] + 1, "Risk in %": (100 * shown["prob"]).round(1), "Range from": (100 * shown["low"]).round(1),
        "Range to": (100 * shown["high"]).round(1), "Expected gain": shown["gain"].round(1),
        "Contact": np.where(shown["contact"], "yes", "no"), "Open": np.where(shown["open"], "yes", ""),
    }), hide_index=True, width="stretch", height=320)
st.info("A high risk does not mean that a contact helps. The list assumes the same success rate for every leaver. "
        "Notebook 05 shows with a randomised test that the customers at risk are not always those who react.")
