"""Scores with uncertainty, calibration, and the value of a retention offer."""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from churn.config import CUSTOMER_VALUE, OFFER_COST, OUTER_FOLDS, SUCCESS_RATE

METRICS = {
    "PR-AUC": average_precision_score,
    "ROC-AUC": roc_auc_score,
    "Brier": brier_score_loss,
    "Log loss": log_loss,
}


def fold_scores(oof: pd.DataFrame) -> pd.DataFrame:
    """One row per model and outer test fold."""
    rows = [
        {"model": model, "fold": fold, **{m: f(g["y"], g["prob"]) for m, f in METRICS.items()}}
        for (model, fold), g in oof.groupby(["model", "fold"])
    ]
    return pd.DataFrame(rows)


def corrected_interval(values: np.ndarray, test_share: float = 1 / OUTER_FOLDS, level: float = 0.95):
    """Mean and t-interval for repeated cross-validation (Nadeau and Bengio, 2003).

    Training sets overlap between folds, so the folds are not independent and
    the plain standard error is too small. The correction adds n_test / n_train.
    """
    values = np.asarray(values, float)
    k = len(values)
    se = np.sqrt((1 / k + test_share / (1 - test_share)) * values.var(ddof=1))
    half = stats.t.ppf(0.5 + level / 2, k - 1) * se
    return values.mean(), values.mean() - half, values.mean() + half


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean with corrected 95% interval per model, best PR-AUC first."""
    out = {}
    for model, g in scores.groupby("model"):
        row = {}
        for metric in METRICS:
            row[metric], row[f"{metric} low"], row[f"{metric} high"] = corrected_interval(g[metric])
        out[model] = row
    return pd.DataFrame(out).T.sort_values("PR-AUC", ascending=False)


def compare(scores: pd.DataFrame, reference: str, metric: str = "PR-AUC") -> pd.DataFrame:
    """Paired difference to the reference model on the same test folds."""
    wide = scores.pivot(index="fold", columns="model", values=metric)
    rows = {m: corrected_interval(wide[m] - wide[reference]) for m in wide if m != reference}
    return pd.DataFrame(rows, index=["difference", "low", "high"]).T.sort_values("difference")


# ── Calibration ───────────────────────────────────────────────────────────────

def calibration_line(y, prob) -> tuple[float, float]:
    """Intercept and slope of a logistic regression of the outcome on the logit.

    0 and 1 are ideal. A slope below 1 means that the probabilities are too extreme.
    """
    p = np.clip(np.asarray(prob, float), 1e-6, 1 - 1e-6)
    z, y = np.log(p / (1 - p)), np.asarray(y, float)

    def loss(b):
        eta = b[0] + b[1] * z
        return np.mean(np.logaddexp(0, eta) - y * eta)

    return tuple(minimize(loss, [0.0, 1.0], method="BFGS").x)


def reliability(y, prob, n_bins: int = 10) -> pd.DataFrame:
    """Observed rate per equally filled bin, with a 95% Wilson interval."""
    d = pd.DataFrame({"y": np.asarray(y), "prob": np.asarray(prob)})
    d["bin"] = pd.qcut(d["prob"].rank(method="first"), n_bins, labels=False)
    t = d.groupby("bin").agg(predicted=("prob", "mean"), observed=("y", "mean"), n=("y", "size"))
    z = 1.96
    centre = (t.observed + z**2 / (2 * t.n)) / (1 + z**2 / t.n)
    half = z * np.sqrt(t.observed * (1 - t.observed) / t.n + z**2 / (4 * t.n**2)) / (1 + z**2 / t.n)
    return t.assign(low=centre - half, high=centre + half)


# ── Decision ──────────────────────────────────────────────────────────────────

def profit_threshold(value=CUSTOMER_VALUE, cost=OFFER_COST, success=SUCCESS_RATE) -> float:
    """Contact a customer if prob * success * value > cost.

    The threshold follows from the assumptions alone. It needs no labels, so it
    cannot be tuned on the test set, but it needs calibrated probabilities.
    """
    return cost / (success * value)


def profit(y, prob, threshold, value=CUSTOMER_VALUE, cost=OFFER_COST, success=SUCCESS_RATE) -> float:
    """Expected profit per 1'000 customers if everyone above the threshold is contacted."""
    y, contact = np.asarray(y), np.asarray(prob) >= threshold
    return 1000 * float(np.mean(contact * (y * success * value - cost)))


def decision_table(oof: pd.DataFrame, threshold: float, **economics) -> pd.DataFrame:
    """Precision, recall and profit at one threshold, averaged over the test folds."""
    rows = []
    for (model, fold), g in oof.groupby(["model", "fold"]):
        hit = g["prob"] >= threshold
        rows.append(
            {
                "model": model,
                "contacted": hit.mean(),
                "precision": g.loc[hit, "y"].mean(),
                "recall": g.loc[hit, "y"].sum() / g["y"].sum(),
                "profit": profit(g["y"], g["prob"], threshold, **economics),
            }
        )
    return pd.DataFrame(rows).groupby("model").mean().sort_values("profit", ascending=False)


# ── Uncertainty of a single probability ───────────────────────────────────────

def venn_abers(oof: pd.DataFrame) -> pd.DataFrame:
    """Range [p0, p1] around each probability, for one model and one repeat.

    Each test fold is calibrated on the out-of-fold predictions of the other
    folds. The fold models differ slightly, so the exact finite-sample guarantee
    of one split does not carry over. The calibration is checked instead.
    """
    from pyconformal import VennAbers

    out = oof.copy()
    for fold in oof["fold"].unique():
        test = oof["fold"] == fold
        va = VennAbers().calibrate(scores=oof.loc[~test, "prob"].to_numpy(), y=oof.loc[~test, "y"].to_numpy())
        scores = oof.loc[test, "prob"].to_numpy()
        low, high = np.asarray(va.predict_p0_p1(scores=scores)).T
        out.loc[test, ["low", "high"]] = np.column_stack([low, high])
        out.loc[test, "calibrated"] = va.predict_proba(scores=scores)[:, 1]
    return out


def contact_list(ranges: pd.DataFrame, value=CUSTOMER_VALUE, cost=OFFER_COST, success=SUCCESS_RATE) -> pd.DataFrame:
    """Decision per customer, best expected gain first. `ranges` is the result of `venn_abers`.

    A customer is open if the threshold lies inside the range, so that the data does not settle the decision.
    """
    threshold = profit_threshold(value, cost, success)
    out = ranges[["row", "prob", "low", "high"]].copy()
    out["gain"] = out["prob"] * success * value - cost
    out["contact"] = out["prob"] >= threshold
    out["open"] = (out["low"] < threshold) & (out["high"] >= threshold)
    return out.sort_values("gain", ascending=False, ignore_index=True)
