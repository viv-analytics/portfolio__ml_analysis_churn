"""Model registry and repeated, nested cross-validation.

No model uses class weights. Weights change the predicted probabilities, and
calibration then has to undo the change. The threshold handles unequal costs.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import (
    ParameterSampler,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn.config import CATEGORICAL_COLS, N_CANDIDATES, N_REPEATS, OUTER_FOLDS, RANDOM_SEED
from churn.preprocessing import linear_preprocessor, spline_preprocessor, tree_preprocessor


class CatBoost(CatBoostClassifier):
    """CatBoost that receives the raw table: native categories and missing values."""

    def _prepare(self, X):
        X = X.copy()
        X[CATEGORICAL_COLS] = X[CATEGORICAL_COLS].astype(object).fillna("missing").astype(str)
        return X

    def fit(self, X, y, **kwargs):
        return super().fit(self._prepare(X), y, cat_features=CATEGORICAL_COLS, **kwargs)

    def predict_proba(self, X, **kwargs):
        return super().predict_proba(self._prepare(X), **kwargs)


def _pipe(preprocessor, model) -> Pipeline:
    return Pipeline([("prep", preprocessor), ("model", model)])


def build_model(name: str, **params):
    """Create an unfitted model. Each fit uses one thread, folds run in parallel."""
    seed = RANDOM_SEED
    if name == "Logistic regression":
        return _pipe(linear_preprocessor(), LogisticRegression(max_iter=5000, **params))
    if name == "Spline logistic":
        return _pipe(spline_preprocessor(), LogisticRegression(max_iter=5000, **params))
    if name == "Random forest":
        return _pipe(tree_preprocessor(), RandomForestClassifier(300, n_jobs=1, random_state=seed, **params))
    if name == "XGBoost":
        return _pipe(tree_preprocessor(), XGBClassifier(n_jobs=1, random_state=seed, **params))
    if name == "CatBoost":
        return CatBoost(verbose=0, thread_count=1, random_seed=seed, allow_writing_files=False, **params)
    raise KeyError(name)


SEARCH_SPACE = {
    "Logistic regression": {"C": [0.01, 0.1, 1, 10]},
    "Spline logistic": {"C": [0.01, 0.1, 1, 10]},
    "Random forest": {"min_samples_leaf": [1, 2, 5], "max_features": ["sqrt", 0.4, 0.7]},
    "XGBoost": {
        "n_estimators": [150, 300, 600],
        "learning_rate": [0.03, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.6, 0.9],
    },
    "CatBoost": {
        "iterations": [300, 600],
        "learning_rate": [0.05, 0.1, 0.2],
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1, 3, 6],
    },
}


def candidates(name: str) -> list[dict]:
    """The same random candidates in every outer fold."""
    space = SEARCH_SPACE[name]
    size = int(np.prod([len(v) for v in space.values()]))
    return list(ParameterSampler(space, min(N_CANDIDATES, size), random_state=RANDOM_SEED))


def tune(name: str, X: pd.DataFrame, y: pd.Series, n_splits: int = 3) -> dict:
    """Pick the candidate with the lowest cross-validated log loss.

    Log loss is a proper scoring rule, so it rewards good probabilities and not
    only a good order. The profit threshold needs the probabilities.
    """
    folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=RANDOM_SEED).split(X, y))
    scores = []
    for params in candidates(name):
        losses = [
            log_loss(
                y.iloc[te],
                build_model(name, **params).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1],
            )
            for tr, te in folds
        ]
        scores.append(np.mean(losses))
    return candidates(name)[int(np.argmin(scores))]


def _outer_fold(name, X, y, fold, train, test) -> pd.DataFrame:
    X_train, y_train = X.iloc[train], y.iloc[train]
    params = tune(name, X_train, y_train)
    prob = build_model(name, **params).fit(X_train, y_train).predict_proba(X.iloc[test])[:, 1]
    return pd.DataFrame(
        {"model": name, "fold": fold, "row": test, "y": y.iloc[test].to_numpy(), "prob": prob}
    )


def outer_splits(X, y, n_repeats: int = N_REPEATS):
    """Repeated stratified folds, identical for all models, so scores are paired."""
    return RepeatedStratifiedKFold(
        n_splits=OUTER_FOLDS, n_repeats=n_repeats, random_state=RANDOM_SEED
    ).split(X, y)


def nested_cv(name: str, X: pd.DataFrame, y: pd.Series, n_jobs: int = -1) -> pd.DataFrame:
    """Out-of-fold predictions. The outer test fold never takes part in tuning."""
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_outer_fold)(name, X, y, i, tr, te) for i, (tr, te) in enumerate(outer_splits(X, y))
    )
    return pd.concat(parts, ignore_index=True)
