"""EDA plot helpers: distributions, feature vs target, missing, correlation."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from churn.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    FIGURES_DIR,
    NUMERIC_COLS,
    ROOT,
    TARGET,
)

_PALETTE = {"0": "#4C9BE8", "1": "#E8694C"}


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path.relative_to(ROOT)}")


def plot_class_balance(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Bar chart of churn vs non-churn counts with percentage labels."""
    counts = df[TARGET].value_counts().sort_index()
    labels = ["No Churn (0)", "Churn (1)"]
    colors = ["#4C9BE8", "#E8694C"]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, count in zip(bars, counts.values):
        pct = count / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 20,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_title("Class Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_ylim(0, counts.max() * 1.2)
    sns.despine(ax=ax)
    plt.tight_layout()
    if save:
        _save(fig, "class_balance")
    return fig


def plot_missing_heatmap(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Heatmap of missing value proportions per column."""
    miss_pct = (df.isnull().mean() * 100).sort_values(ascending=False)
    miss_pct = miss_pct[miss_pct > 0]

    if miss_pct.empty:
        print("No missing values found.")
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center", fontsize=12)
        ax.axis("off")
        return fig

    fig, ax = plt.subplots(figsize=(8, max(3, len(miss_pct) * 0.4)))
    miss_df = miss_pct.to_frame("Missing %")
    sns.heatmap(
        miss_df.T,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "Missing %"},
        ax=ax,
    )
    ax.set_title("Missing Value Proportions (%)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, "missing_heatmap")
    return fig


def plot_numeric_distributions(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Grid of histograms + KDE for all numeric columns, split by churn."""
    n_cols = 3
    n_rows = int(np.ceil(len(NUMERIC_COLS) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(NUMERIC_COLS):
        ax = axes[i]
        for churn_val, color in [(0, "#4C9BE8"), (1, "#E8694C")]:
            subset = df[df[TARGET] == churn_val][col].dropna()
            ax.hist(subset, bins=30, alpha=0.5, color=color, density=True,
                    label=f"Churn={churn_val}")
            subset.plot.kde(ax=ax, color=color, linewidth=1.5)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.legend(fontsize=8)
        sns.despine(ax=ax)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Numeric Feature Distributions by Churn", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        _save(fig, "numeric_distributions")
    return fig


def plot_categorical_distributions(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Stacked bar charts for categorical columns showing churn rate per category."""
    n_cols = 2
    all_cats = CATEGORICAL_COLS + BINARY_COLS
    n_rows = int(np.ceil(len(all_cats) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, n_rows * 3.5))
    axes = axes.flatten()

    for i, col in enumerate(all_cats):
        ax = axes[i]
        ct = pd.crosstab(df[col], df[TARGET], normalize="index") * 100
        ct.columns = ["No Churn", "Churn"]
        ct.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=["#4C9BE8", "#E8694C"],
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_title(f"{col} (churn rate %)", fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("% of category")
        ax.tick_params(axis="x", rotation=30)
        ax.legend(fontsize=8)
        sns.despine(ax=ax)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Categorical Feature Distributions by Churn", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        _save(fig, "categorical_distributions")
    return fig


def plot_correlation_matrix(df: pd.DataFrame, save: bool = True) -> plt.Figure:
    """Correlation heatmap for numeric features + target."""
    cols = NUMERIC_COLS + BINARY_COLS + [TARGET]
    corr = df[cols].corr()

    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.3,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, "correlation_matrix")
    return fig


def plot_churn_rate_by_feature(
    df: pd.DataFrame,
    feature: str,
    n_bins: int = 10,
    save: bool = True,
) -> plt.Figure:
    """For a numeric feature: bin it and plot churn rate per bin."""
    fig, ax = plt.subplots(figsize=(8, 4))
    temp = df[[feature, TARGET]].copy()

    if df[feature].nunique() > n_bins:
        temp["bin"] = pd.cut(temp[feature], bins=n_bins)
    else:
        temp["bin"] = temp[feature]

    rates = temp.groupby("bin")[TARGET].agg(["mean", "count"]).reset_index()
    rates.columns = ["bin", "churn_rate", "count"]
    rates = rates.dropna(subset=["bin"])

    bars = ax.bar(
        range(len(rates)),
        rates["churn_rate"],
        color="#E8694C",
        alpha=0.8,
        edgecolor="white",
    )
    ax.set_xticks(range(len(rates)))
    ax.set_xticklabels([str(b) for b in rates["bin"]], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Churn Rate")
    ax.set_title(f"Churn Rate by {feature}", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1)
    ax.axhline(df[TARGET].mean(), color="navy", linestyle="--", linewidth=1.5, label="Overall mean")
    ax.legend()
    sns.despine(ax=ax)
    plt.tight_layout()
    if save:
        _save(fig, f"churn_rate_{feature.lower()}")
    return fig


def run_full_eda(df: pd.DataFrame) -> None:
    """Run all EDA plots and print summary statistics."""
    print("=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"\nTarget distribution:\n{df[TARGET].value_counts()}")
    print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nNumeric describe:\n{df[NUMERIC_COLS].describe().round(2)}")

    plot_class_balance(df)
    plot_missing_heatmap(df)
    plot_numeric_distributions(df)
    plot_categorical_distributions(df)
    plot_correlation_matrix(df)
    plot_churn_rate_by_feature(df, "Tenure")
    plot_churn_rate_by_feature(df, "CashbackAmount")
    print("\nEDA complete — figures saved to outputs/figures/")
