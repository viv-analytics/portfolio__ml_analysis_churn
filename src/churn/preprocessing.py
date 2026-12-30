"""Preprocessing for linear models and for tree models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer, StandardScaler

from churn.config import BINARY_COLS, CATEGORICAL_COLS, NUMERIC_COLS


def _columns(numeric, categorical) -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_COLS),
            ("categorical", categorical, CATEGORICAL_COLS),
            ("binary", "passthrough", BINARY_COLS),
        ],
        verbose_feature_names_out=False,
    )


def linear_preprocessor() -> ColumnTransformer:
    """Median imputation and one straight line per numeric feature."""
    return _columns(
        make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
        OneHotEncoder(handle_unknown="ignore"),
    )


def spline_preprocessor(n_knots: int = 6) -> ColumnTransformer:
    """Cubic splines for the shape of each effect, plus a flag for missing values."""
    return _columns(
        make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True),
            SplineTransformer(n_knots=n_knots, degree=3, knots="quantile"),
        ),
        OneHotEncoder(handle_unknown="ignore"),
    )


def tree_preprocessor() -> ColumnTransformer:
    """One-hot categories. Missing numbers stay missing, the trees split on them."""
    return _columns(
        FunctionTransformer(feature_names_out="one-to-one"),
        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
    )
