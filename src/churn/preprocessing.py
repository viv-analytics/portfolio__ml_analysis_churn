"""Feature preprocessing: ColumnTransformer with per-type pipelines."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.config import BINARY_COLS, CATEGORICAL_COLS, NUMERIC_COLS


def build_preprocessor() -> ColumnTransformer:
    """Build a 3-branch ColumnTransformer:

    Branch 1 — numeric:    SimpleImputer(median) → StandardScaler
    Branch 2 — categorical: SimpleImputer(most_frequent) → OneHotEncoder(drop='first')
    Branch 3 — binary:     passthrough (Complain is already 0/1, no scaling needed)

    Note on CatBoost: CatBoost has native categorical handling that can outperform
    OHE, but wrapping in ColumnTransformer keeps a uniform sklearn API across all
    4 models. Trade-off acknowledged and accepted for pipeline consistency.
    """
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",          # avoids multicollinearity
                    handle_unknown="ignore",  # silently zeros unseen categories
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, NUMERIC_COLS),
            ("categorical", categorical_pipe, CATEGORICAL_COLS),
            ("binary", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,  # cleaner feature names
    )

    return preprocessor


def build_pipeline(estimator) -> Pipeline:
    """Wrap preprocessor + estimator into a single sklearn Pipeline.

    Parameters
    ----------
    estimator : sklearn-compatible classifier
        The model to fit after preprocessing.

    Returns
    -------
    Pipeline with steps: [('preprocessor', ...), ('classifier', estimator)]
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def get_feature_names_out(preprocessor: ColumnTransformer) -> list[str]:
    """Extract post-transform feature names from a fitted ColumnTransformer.

    Required for SHAP analysis which needs named features to label plots.
    Call after fitting the preprocessor.

    Returns
    -------
    List of feature name strings in the same order as the transformed columns.
    """
    return list(preprocessor.get_feature_names_out())


def transform_and_verify(
    preprocessor: ColumnTransformer,
    X: pd.DataFrame,
    split_name: str = "data",
) -> np.ndarray:
    """Transform X and assert no NaNs remain (preprocessing sanity check)."""
    X_t = preprocessor.transform(X)
    null_count = np.isnan(X_t).sum()
    assert null_count == 0, f"{split_name}: {null_count} NaNs remain after preprocessing"
    print(f"{split_name}: {X_t.shape[0]} rows × {X_t.shape[1]} cols — no nulls ✓")
    return X_t
