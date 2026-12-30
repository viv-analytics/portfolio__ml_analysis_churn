"""Figures of the validation, decision, uplift and survival notebooks."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from churn.config import FIGURES_DIR

INK, BLUE, ORANGE, GREY = "#27304F", "#4C5FD5", "#D96C2C", "#9AA1B5"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GREY, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlesize": 12, "legend.frameon": False,
})


def save(fig, name: str):
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    return fig


def _intervals(ax, t: pd.DataFrame, colours, digits=3):
    """Horizontal dots with intervals. `t` has the columns value, low and high."""
    t = t.iloc[::-1]
    for i, (row, c) in enumerate(zip(t.itertuples(), list(colours)[::-1])):
        ax.plot([row.low, row.high], [i, i], color=c, lw=2.5, alpha=.5)
        ax.plot(row.value, i, "o", color=c, ms=8)
        ax.annotate(f"{row.value:.{digits}f}", (row.value, i), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=10)
    ax.set_yticks(range(len(t)), t.index)
    ax.set_ylim(-.6, len(t) - .3)


def plot_leak(t: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 3.4))
    _intervals(ax, t, [ORANGE, ORANGE, BLUE, BLUE])
    ax.set(xlabel="PR-AUC of the same CatBoost model", title="The hidden copy inflates the score")
    return save(fig, "leakage")


def plot_models(summary: pd.DataFrame, base_rate: float):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, metric, title in zip(axes, ["PR-AUC", "Brier"], ["PR-AUC, higher is better", "Brier score, lower is better"]):
        t = summary[[metric, f"{metric} low", f"{metric} high"]].set_axis(["value", "low", "high"], axis=1)
        _intervals(ax, t, [BLUE] * len(t))
        ax.set_title(title)
    axes[1].axvline(base_rate * (1 - base_rate), color=GREY, ls="--", lw=1)
    axes[1].annotate("no model", (base_rate * (1 - base_rate), -.45), ha="right", color=GREY, xytext=(-4, 0),
                     textcoords="offset points")
    return save(fig, "model_comparison")


def plot_reliability(tables: dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, len(tables), figsize=(4.4 * len(tables), 4.2), sharey=True, squeeze=False)
    for ax, (name, t) in zip(axes[0], tables.items()):
        ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1)
        ax.errorbar(t.predicted, t.observed, yerr=[(t.observed - t.low).clip(lower=0), (t.high - t.observed).clip(lower=0)],
                    fmt="o", color=BLUE, ecolor=BLUE, elinewidth=1.5)
        ax.set(title=name, xlabel="Predicted probability", xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    axes[0][0].set_ylabel("Observed share of leavers")
    return save(fig, "reliability")


def plot_profit(grid, curves: dict[str, np.ndarray], threshold: float, everyone: float):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (name, values), c in zip(curves.items(), [BLUE, ORANGE, GREY]):
        ax.plot(grid, values, color=c, lw=2, label=name)
    ax.axvline(threshold, color=INK, ls="--", lw=1)
    ax.annotate(f"threshold from the assumptions: {threshold:.2f}", (threshold, ax.get_ylim()[0]), xytext=(6, 8),
                textcoords="offset points")
    ax.axhline(everyone, color=GREY, lw=1, ls=":")
    ax.annotate("contact everyone", (1, everyone), ha="right", va="bottom", color=GREY)
    ax.set(xlabel="Contact customers above this probability", ylabel="Profit per 1'000 customers",
           title="Profit is flat around the threshold")
    ax.legend()
    return save(fig, "profit_curve")


def plot_shap(importance: pd.Series, tenure, tenure_shap, complain):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=[1, 1.2])
    top = importance.head(8).iloc[::-1]
    a.barh(top.index, top, color=BLUE)
    a.set(title="What moves the prediction", xlabel="Mean absolute SHAP value (log-odds)")
    for flag, c, label in [(0, GREY, "No complaint"), (1, ORANGE, "Complaint")]:
        m = np.asarray(complain) == flag
        b.scatter(np.asarray(tenure)[m], np.asarray(tenure_shap)[m], s=14, alpha=.6, color=c, label=label)
    b.axhline(0, color=INK, lw=.8)
    b.set(title="The first two months carry most of the risk", xlabel="Tenure in months", ylabel="SHAP value of tenure")
    b.legend()
    return save(fig, "shap")


def plot_uplift(by_uplift: pd.DataFrame, by_risk: pd.DataFrame, average: float):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, t, title, c in [(axes[0], by_uplift, "Ranked by predicted uplift", BLUE),
                            (axes[1], by_risk, "Ranked by predicted risk", ORANGE)]:
        ax.axhline(100 * average, color=GREY, ls="--", lw=1)
        ax.errorbar(t.index, 100 * t.effect, yerr=[100 * (t.effect - t.low), 100 * (t.high - t.effect)],
                    fmt="o", ms=8, color=c, elinewidth=2)
        ax.set(title=title, xlabel="Fifth of customers, 1 = contacted first", xticks=t.index)
    axes[0].set_ylabel("Extra visits caused by the e-mail\n(percentage points)")
    return save(fig, "uplift")


def plot_survival(observed, predicted: dict[str, np.ndarray], groups: pd.DataFrame):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    days = 30 * np.arange(1, len(observed) + 1)
    a.plot(days, 100 * observed, "o-", color=INK, lw=2, label="Observed")
    for (name, p), c in zip(predicted.items(), [GREY, BLUE, ORANGE]):
        a.plot(days, 100 * p, "--", color=c, lw=2, label=name)
    a.set(title="Customers without a new order", xlabel="Days after 1 June 2011", ylabel="Share in %", ylim=(0, 100))
    a.legend()
    b.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1)
    b.errorbar(100 * groups.predicted, 100 * groups.observed,
               yerr=[100 * (groups.observed - groups.low), 100 * (groups.high - groups.observed)], fmt="o", color=BLUE)
    b.set(title="No order within 90 days, by risk group", xlabel="Predicted in %", ylabel="Observed in %")
    return save(fig, "survival")
