"""Uplift modelling on the Hillstrom e-mail experiment (randomised, 64'000 customers)."""

from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import StratifiedKFold

from churn.config import RANDOM_SEED

KAGGLE_HILLSTROM = "bofulee/kevin-hillstrom-minethatdata-e-mailanalytics"
FEATURES = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]
CATEGORIES = ["zip_code", "channel"]


def load_hillstrom(path: Path | None = None) -> pd.DataFrame:
    """Two arms of the experiment: women's e-mail (treated) against no e-mail."""
    if path is None:
        import kagglehub

        path = next(Path(kagglehub.dataset_download(KAGGLE_HILLSTROM)).rglob("*.csv"))
    df = pd.read_csv(path)
    df = df[df["segment"].isin(["Womens E-Mail", "No E-Mail"])].reset_index(drop=True)
    df[CATEGORIES] = df[CATEGORIES].astype("category")
    df["treated"] = (df["segment"] == "Womens E-Mail").astype(int)
    return df


def _model(cls, **kw):
    return cls(n_estimators=150, learning_rate=0.03, num_leaves=8, min_child_samples=200,
               random_state=RANDOM_SEED, verbose=-1, n_jobs=2, **kw)


def cross_fitted_scores(df: pd.DataFrame, outcome: str = "visit", n_splits: int = 5) -> pd.DataFrame:
    """Out-of-fold ranking by uplift (DR-learner) and by risk, plus doubly robust scores.

    `risk` is the predicted outcome without an e-mail, which is what a churn or
    response model delivers. `uplift` is the predicted effect of the e-mail.
    `dr` is an unbiased score of the individual effect, used only for evaluation.
    """
    X, y, w = df[FEATURES], df[outcome].to_numpy(float), df["treated"].to_numpy()
    out = pd.DataFrame(index=df.index, columns=["uplift", "risk", "dr"], dtype=float)
    folds = StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_SEED)
    for train, test in folds.split(X, 2 * y + w):
        e = w[train].mean()
        # nuisance models, cross-fitted inside the training part
        dr_train = np.zeros(len(train))
        for a, b in StratifiedKFold(3, shuffle=True, random_state=1).split(X.iloc[train], w[train]):
            a, b = train[a], train[b]
            m = [_model(LGBMClassifier).fit(X.iloc[a[w[a] == t]], y[a[w[a] == t]]) for t in (0, 1)]
            mu0, mu1 = (k.predict_proba(X.iloc[b])[:, 1] for k in m)
            dr_train[np.searchsorted(train, b)] = _dr(y[b], w[b], mu0, mu1, e)
        effect = _model(LGBMRegressor).fit(X.iloc[train], dr_train)
        full = [_model(LGBMClassifier).fit(X.iloc[train[w[train] == t]], y[train[w[train] == t]]) for t in (0, 1)]
        mu0, mu1 = (k.predict_proba(X.iloc[test])[:, 1] for k in full)
        out.iloc[test, 0] = effect.predict(X.iloc[test])
        out.iloc[test, 1] = mu0
        out.iloc[test, 2] = _dr(y[test], w[test], mu0, mu1, e)
    return out


def _dr(y, w, mu0, mu1, e):
    return mu1 - mu0 + w * (y - mu1) / e - (1 - w) * (y - mu0) / (1 - e)


def average_effect(dr: np.ndarray) -> tuple[float, float, float]:
    m, se = np.mean(dr), np.std(dr, ddof=1) / np.sqrt(len(dr))
    return m, m - 1.96 * se, m + 1.96 * se


def effect_by_group(score, dr, n_groups: int = 5) -> pd.DataFrame:
    """Average effect per group of the ranking, highest score first."""
    group = pd.qcut(-pd.Series(np.asarray(score)).rank(method="first"), n_groups, labels=False)
    rows = [average_effect(np.asarray(dr)[group == g]) for g in range(n_groups)]
    return pd.DataFrame(rows, columns=["effect", "low", "high"], index=range(1, n_groups + 1))


def autoc(score, dr) -> float:
    """Area under the targeting curve: mean gain of the top share over the average."""
    dr = np.asarray(dr)[np.argsort(-np.asarray(score), kind="stable")]
    return float(np.mean(np.cumsum(dr) / np.arange(1, len(dr) + 1)) - dr.mean())


def autoc_bootstrap(scores: pd.DataFrame, n: int = 500) -> pd.DataFrame:
    """Bootstrap interval of the AUTOC for both rankings and for their difference."""
    rng, v = np.random.default_rng(RANDOM_SEED), scores.to_numpy()
    draws = []
    for _ in range(n):
        s = v[rng.integers(0, len(v), len(v))]
        u, r = autoc(s[:, 0], s[:, 2]), autoc(s[:, 1], s[:, 2])
        draws.append((u, r, u - r))
    u, r = autoc(scores.uplift, scores.dr), autoc(scores.risk, scores.dr)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return pd.DataFrame({"autoc": [u, r, u - r], "low": low, "high": high},
                        index=["rank by uplift", "rank by risk", "difference"])
