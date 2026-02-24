"""Model registry, hyperparameter grids, training, calibration, and persistence."""

import pickle
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from churn.config import CV_FOLDS, MODELS_DIR, N_ITER_SEARCH, RANDOM_SEED, ROOT
from churn.preprocessing import build_pipeline

# ── Model Registry ────────────────────────────────────────────────────────────
# All models address class imbalance natively (no SMOTE):
#   - LogReg/RF: class_weight='balanced' rescales sample weights
#   - XGB: scale_pos_weight = neg/pos ratio (≈4 for this dataset)
#   - CatBoost: auto_class_weights='Balanced' computes weights from data

MODEL_REGISTRY = {
    "logreg": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="saga",   # supports both l1 and l2
        random_state=RANDOM_SEED,
    ),
    "random_forest": RandomForestClassifier(
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_SEED,
    ),
    "xgboost": XGBClassifier(
        eval_metric="logloss",
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbosity=0,
        # scale_pos_weight set dynamically from y_train in run_cross_validation / tune_model
    ),
    "catboost": CatBoostClassifier(
        auto_class_weights="Balanced",
        verbose=0,
        random_seed=RANDOM_SEED,
    ),
}

# ── Hyperparameter Grids ──────────────────────────────────────────────────────
# Keys are prefixed with 'classifier__' to target the Pipeline step.

PARAM_GRIDS = {
    "logreg": {
        "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
        "classifier__penalty": ["l1", "l2"],
    },
    "random_forest": {
        "classifier__n_estimators": [100, 200, 400],
        "classifier__max_depth": [None, 5, 10, 20],
        "classifier__min_samples_leaf": [1, 2, 5],
        "classifier__max_features": ["sqrt", "log2"],
    },
    "xgboost": {
        "classifier__n_estimators": [100, 200, 400],
        "classifier__max_depth": [3, 5, 7],
        "classifier__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "classifier__subsample": [0.7, 0.8, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 1.0],
    },
    "catboost": {
        "classifier__iterations": [100, 200, 400],
        "classifier__depth": [4, 6, 8],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__l2_leaf_reg": [1, 3, 5],
    },
}

# Calibration method per model type
# isotonic: tree-based, non-parametric, handles complex probability distortions
# sigmoid: LR, already roughly calibrated — Platt scaling for fine-tuning
CALIBRATION_METHODS: dict[str, Literal["beta", "sigmoid", "isotonic"]] = {
    "logreg": "sigmoid",
    "random_forest": "beta",
    "xgboost": "beta",
    "catboost": "beta",
}


def _get_estimator(model_name: str, y: pd.Series):
    """Return the base estimator, with scale_pos_weight set from y for XGBoost."""
    estimator = MODEL_REGISTRY[model_name]
    if model_name == "xgboost":
        neg = int((y == 0).sum())
        pos = int((y == 1).sum())
        estimator = estimator.set_params(scale_pos_weight=round(neg / pos, 2))
    return estimator


def get_cv() -> StratifiedKFold:
    """Return a StratifiedKFold that preserves class ratios in each fold."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)


def run_cross_validation(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict:
    """Run stratified k-fold CV on the default (untuned) pipeline.

    Scoring includes proper scoring rules: brier_score and neg_log_loss,
    plus PR-AUC (average_precision) and ROC-AUC.

    Returns
    -------
    dict with mean ± std for each metric.
    """
    pipeline = build_pipeline(_get_estimator(model_name, y))
    scoring = {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "brier_score": "neg_brier_score",
        "log_loss": "neg_log_loss",
    }
    results = cross_validate(
        pipeline,
        X,
        y,
        cv=get_cv(),
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )
    summary = {}
    for metric, scores in results.items():
        if metric.startswith("test_"):
            name = metric.replace("test_", "")
            # sklearn negates brier and log_loss — flip back
            vals = -scores if name in ("brier_score", "log_loss") else scores
            summary[name] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    print(f"\n[{model_name}] Cross-validation results:")
    for k, v in summary.items():
        print(f"  {k:20s}: {v['mean']:.4f} ± {v['std']:.4f}")
    return summary


def tune_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_iter: int = N_ITER_SEARCH,
) -> RandomizedSearchCV:
    """Hyperparameter tuning via RandomizedSearchCV.

    Primary scoring: average_precision (PR-AUC) — more appropriate than
    roc_auc for imbalanced data where the minority (churn) class matters most.

    Returns fitted RandomizedSearchCV; best estimator is a Pipeline.
    """
    pipeline = build_pipeline(_get_estimator(model_name, y))
    search = RandomizedSearchCV(
        estimator=pipeline,
        param_distributions=PARAM_GRIDS[model_name],
        n_iter=n_iter,
        scoring="average_precision",
        cv=get_cv(),
        n_jobs=-1,
        random_state=RANDOM_SEED,
        refit=True,
        verbose=1,
    )
    search.fit(X, y)
    print(
        f"\n[{model_name}] Best PR-AUC: {search.best_score_:.4f}"
        f"\n  Params: {search.best_params_}"
    )
    return search


class _BetaCalibrator:
    """Beta calibration (Kull et al., 2017).

    Fits logistic regression on [log(p), log(1-p)] — a two-parameter
    transformation that allows asymmetric correction of the calibration curve.
    Unlike Platt scaling (which uses log(p/(1-p)) and forces symmetry), beta
    calibration can independently correct the lower and upper ends of the
    probability range.

    Reference: Kull, M., Silva Filho, T. M., & Flach, P. (2017).
    Beta calibration: a well-founded and easily implemented improvement on
    logistic calibration for binary classifiers.
    """

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "_BetaCalibrator":
        eps = 1e-12
        p = np.clip(probs, eps, 1 - eps)
        features = np.column_stack([np.log(p), np.log(1.0 - p)])
        # High C = minimal regularisation; calibration sets are small and
        # we don't want shrinkage to pull parameters toward zero.
        self.lr_ = LogisticRegression(C=1e6, solver="lbfgs", fit_intercept=True)
        self.lr_.fit(features, y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        eps = 1e-12
        p = np.clip(probs, eps, 1 - eps)
        features = np.column_stack([np.log(p), np.log(1.0 - p)])
        return self.lr_.predict_proba(features)[:, 1]


class CalibratedPipeline(BaseEstimator, ClassifierMixin):
    """Post-hoc probability calibrator wrapping a fitted sklearn Pipeline.

    Replaces CalibratedClassifierCV(cv='prefit') which was removed in sklearn 1.6.
    Calibrates on a separate held-out set without re-training the underlying model.

    Methods
    -------
    beta     : Beta calibration (Kull et al., 2017) — logistic regression on
               [log(p), log(1-p)], allowing asymmetric correction. Preferred
               for tree-based models.
    sigmoid  : Platt scaling — logistic regression on log(p/(1-p)). Symmetric,
               works well when the base model is already roughly calibrated.
    isotonic : IsotonicRegression — non-parametric, available as a fallback.
    """

    def __init__(self, pipeline: Pipeline, method: Literal["beta", "sigmoid", "isotonic"] = "beta"):
        self.pipeline = pipeline
        self.method = method

    def fit(self, X_cal: pd.DataFrame, y_cal: pd.Series) -> "CalibratedPipeline":
        probs = self.pipeline.predict_proba(X_cal)[:, 1]
        y = np.array(y_cal)
        if self.method == "beta":
            self.calibrator_ = _BetaCalibrator().fit(probs, y)
        elif self.method == "sigmoid":
            self.calibrator_ = LogisticRegression(C=1.0, solver="lbfgs")
            self.calibrator_.fit(probs.reshape(-1, 1), y)
        else:  # isotonic
            self.calibrator_ = IsotonicRegression(out_of_bounds="clip")
            self.calibrator_.fit(probs, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probs = self.pipeline.predict_proba(X)[:, 1]
        if self.method in ("beta", "isotonic"):
            cal = np.clip(self.calibrator_.predict(probs), 0.0, 1.0)
        else:  # sigmoid
            cal = self.calibrator_.predict_proba(probs.reshape(-1, 1))[:, 1]
        return np.column_stack([1.0 - cal, cal])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def calibrate_model(
    fitted_pipeline: Pipeline,
    X_cal: pd.DataFrame,
    y_cal: pd.Series,
    method: Literal["beta", "sigmoid", "isotonic"] | None = None,
    model_name: str | None = None,
) -> CalibratedPipeline:
    """Apply post-hoc probability calibration on the held-out calibration set.

    The underlying pipeline is never re-trained — only the calibrator layer
    is fit on X_cal, y_cal. This is the most principled approach since it
    uses a separate held-out set and avoids leaking calibration info into
    the final test evaluation.

    Parameters
    ----------
    fitted_pipeline : Already-trained sklearn Pipeline
    X_cal : Calibration features (never seen during training)
    y_cal : Calibration labels
    method : 'isotonic' or 'sigmoid'. If None, auto-selects based on model_name.
    model_name : Used for auto-selecting calibration method if method is None.
    """
    if method is None:
        if model_name is None:
            raise ValueError("Provide either method or model_name.")
        method = CALIBRATION_METHODS[model_name]

    calibrated = CalibratedPipeline(pipeline=fitted_pipeline, method=method)
    calibrated.fit(X_cal, y_cal)
    print(f"Calibrated with method='{method}'")
    return calibrated


def save_model(model, name: str) -> Path:
    """Pickle a model to models/{name}.pkl."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / f"{name}.pkl"
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved: {path.relative_to(ROOT)}")
    return path


def load_model(name: str):
    """Load a pickled model from models/{name}.pkl."""
    path = MODELS_DIR / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)
