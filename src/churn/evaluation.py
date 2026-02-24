"""Model evaluation: proper scoring rules, calibration metrics, and plots."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibrationDisplay, calibration_curve
from sklearn.metrics import (
    RocCurveDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    brier_score_loss,
    classification_report,
    log_loss,
    roc_auc_score,
)

from churn.config import FIGURES_DIR, ROOT


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path.relative_to(ROOT)}")


# ── Proper Scoring Rules ──────────────────────────────────────────────────────

def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Brier Skill Score: normalizes Brier score against naive climatology.

    BSS = 1 - (Brier_model / Brier_climatology)
    Climatology: always predict the marginal class frequency.
    BSS = 0 → model equals naive baseline
    BSS = 1 → perfect model
    BSS < 0 → worse than naive baseline
    """
    brier_model = brier_score_loss(y_true, y_prob)
    # Climatology: predict base rate for all samples
    base_rate = float(np.mean(y_true))
    brier_clim = brier_score_loss(y_true, np.full_like(y_prob, base_rate))
    return float(1.0 - brier_model / brier_clim)


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    Bins predicted probabilities, computes |mean_confidence - mean_accuracy|
    per bin, weighted by bin sample count.

    Lower ECE = better calibrated.
    Perfect calibration = ECE of 0.
    """
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_indices = np.digitize(y_prob, bins[1:-1])  # bin each prediction

    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_indices == b
        if mask.sum() == 0:
            continue
        bin_conf = float(np.mean(y_prob[mask]))
        bin_acc = float(np.mean(y_true[mask]))
        bin_weight = mask.sum() / n
        ece += abs(bin_conf - bin_acc) * bin_weight

    return float(ece)


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find threshold maximizing F1 score."""
    thresholds = np.linspace(0.01, 0.99, 200)
    best_f1, best_t = 0.0, 0.5
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        if tp + fp + fn == 0:
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def full_eval_report(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
) -> dict[str, Any]:
    """Comprehensive evaluation of a fitted model on the test set.

    Returns a dict with:
      - brier_score, brier_skill_score, log_loss (proper scoring rules)
      - roc_auc, pr_auc (ranking metrics)
      - ece (calibration quality)
      - classification_report at optimal F1 threshold
      - optimal_threshold
    """
    y_true = np.array(y_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    opt_threshold = find_optimal_threshold(y_true, y_prob)
    y_pred_opt = (y_prob >= opt_threshold).astype(int)

    results = {
        "model_name": model_name,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "brier_skill_score": brier_skill_score(y_true, y_prob),
        "log_loss": float(log_loss(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "ece": expected_calibration_error(y_true, y_prob),
        "optimal_threshold": float(opt_threshold),
        "classification_report": classification_report(y_true, y_pred_opt),
    }

    # Print summary
    print(f"\n{'='*55}")
    print(f"  {model_name.upper()} — Test Set Evaluation")
    print(f"{'='*55}")
    for key in ["brier_score", "brier_skill_score", "log_loss", "roc_auc", "pr_auc", "ece"]:
        print(f"  {key:22s}: {results[key]:.4f}")
    print(f"  {'optimal_threshold':22s}: {results['optimal_threshold']:.3f}")
    print(f"\nClassification Report (threshold={results['optimal_threshold']:.3f}):")
    print(results["classification_report"])

    return results


def compare_models(results_dict: dict[str, dict]) -> pd.DataFrame:
    """Build a clean comparison DataFrame from full_eval_report outputs.

    Parameters
    ----------
    results_dict : {model_name: eval_dict, ...}

    Returns
    -------
    DataFrame sorted by PR-AUC descending.
    """
    rows = []
    for name, r in results_dict.items():
        rows.append({
            "Model": name,
            "Brier Score ↓": round(r["brier_score"], 4),
            "BSS ↑": round(r["brier_skill_score"], 4),
            "Log Loss ↓": round(r["log_loss"], 4),
            "PR-AUC ↑": round(r["pr_auc"], 4),
            "ROC-AUC ↑": round(r["roc_auc"], 4),
            "ECE ↓": round(r["ece"], 4),
        })
    df = pd.DataFrame(rows).sort_values("PR-AUC ↑", ascending=False).reset_index(drop=True)
    return df


# ── Calibration Plots ─────────────────────────────────────────────────────────

def plot_reliability_diagram(
    models_dict: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True,
) -> plt.Figure:
    """Reliability diagram for multiple models on the same axes.

    A perfectly calibrated model lies on the diagonal.
    Curves above diagonal → underconfident; below → overconfident.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))
    for (name, model), color in zip(models_dict.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        CalibrationDisplay.from_predictions(
            y_test,
            y_prob,
            n_bins=10,
            strategy="quantile",
            ref_line=False,   # we draw one shared diagonal below
            ax=ax,
            name=name,
            color=color,
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration", zorder=0)
    ax.set_title("Reliability Diagram (Calibration Curves)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    if save:
        _save(fig, "reliability_diagram")
    return fig


def plot_reliability_pre_post(
    uncalibrated: Any,
    calibrated: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    save: bool = True,
) -> plt.Figure:
    """Side-by-side reliability diagrams: pre- and post-calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, model, title in zip(
        axes,
        [uncalibrated, calibrated],
        [f"{model_name} (uncalibrated)", f"{model_name} (calibrated)"],
    ):
        y_prob = model.predict_proba(X_test)[:, 1]
        CalibrationDisplay.from_predictions(
            np.array(y_test), y_prob, n_bins=10, strategy="quantile",
            ref_line=False, ax=ax, name=title,
        )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.legend(fontsize=9)

    fig.suptitle("Calibration: Before vs After", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, f"calibration_pre_post_{model_name}")
    return fig


# ── ROC / PR Curves ───────────────────────────────────────────────────────────

def plot_roc_pr_curves(
    models_dict: dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    save: bool = True,
) -> plt.Figure:
    """ROC and PR curves for all models on a 1×2 subplot."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(models_dict)))

    for (name, model), color in zip(models_dict.items(), colors):
        y_prob = model.predict_proba(X_test)[:, 1]
        RocCurveDisplay.from_predictions(np.array(y_test), y_prob, ax=ax_roc, name=name, color=color)
        PrecisionRecallDisplay.from_predictions(np.array(y_test), y_prob, ax=ax_pr, name=name, color=color)

    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax_roc.set_title("ROC Curves", fontsize=12, fontweight="bold")
    ax_roc.legend(fontsize=9)

    ax_pr.axhline(y=float(np.mean(y_test)), color="k", linestyle="--", linewidth=1, label="Baseline")
    ax_pr.set_title("Precision-Recall Curves", fontsize=12, fontweight="bold")
    ax_pr.legend(fontsize=9)

    plt.tight_layout()
    if save:
        _save(fig, "roc_pr_curves")
    return fig


def plot_threshold_curve(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "model",
    save: bool = True,
) -> plt.Figure:
    """Plot Precision, Recall, and F1 vs classification threshold.

    Helps identify the optimal operating point for the business use case.
    """
    y_prob = model.predict_proba(X_test)[:, 1]
    thresholds = np.linspace(0.01, 0.99, 200)

    precisions, recalls, f1s = [], [], []
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tp = int(((y_pred == 1) & (y_test == 1)).sum())
        fp = int(((y_pred == 1) & (y_test == 0)).sum())
        fn = int(((y_pred == 0) & (y_test == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    opt_t = thresholds[int(np.argmax(f1s))]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precisions, label="Precision", color="#4C9BE8")
    ax.plot(thresholds, recalls, label="Recall", color="#E8694C")
    ax.plot(thresholds, f1s, label="F1", color="#2CA02C", linewidth=2)
    ax.axvline(opt_t, color="gray", linestyle="--", linewidth=1.5, label=f"Optimal t={opt_t:.2f}")
    ax.set_xlabel("Classification Threshold")
    ax.set_ylabel("Score")
    ax.set_title(f"Threshold Analysis — {model_name}", fontsize=12, fontweight="bold")
    ax.legend()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    sns.despine(ax=ax)
    plt.tight_layout()
    if save:
        _save(fig, f"threshold_curve_{model_name}")
    return fig
