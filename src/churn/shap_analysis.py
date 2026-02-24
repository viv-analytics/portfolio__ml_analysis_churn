"""SHAP model interpretability: global and local explanations."""

from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

from churn.config import FIGURES_DIR, ROOT
from churn.models import CalibratedPipeline
from churn.preprocessing import get_feature_names_out


def _save(fig: plt.Figure, name: str) -> None:
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path.relative_to(ROOT)}")


def extract_classifier_and_data(
    fitted_pipeline: Pipeline | CalibratedPipeline,
    X: pd.DataFrame,
) -> tuple[Any, np.ndarray, list[str]]:
    """Unwrap a Pipeline (optionally wrapped in CalibratedPipeline) to get:
      - The raw classifier (needed by TreeExplainer / LinearExplainer)
      - Preprocessed X as a dense array
      - Feature names after transformation

    TreeExplainer requires the raw model — it cannot accept a Pipeline
    because it needs direct access to tree structure or linear weights.

    Calibration unwrapping strategy:
      CalibratedPipeline.pipeline → the original fitted Pipeline
      Then Pipeline.named_steps['classifier'] → the raw model
    """
    # Unwrap CalibratedPipeline if present
    if isinstance(fitted_pipeline, CalibratedPipeline):
        pipeline = fitted_pipeline.pipeline
    else:
        pipeline = fitted_pipeline

    # Extract preprocessor and classifier from Pipeline
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    # Transform X to get the preprocessed array
    X_transformed = preprocessor.transform(X)

    # Extract feature names from the fitted preprocessor
    feature_names = get_feature_names_out(preprocessor)

    return classifier, X_transformed, feature_names


def compute_shap_values(
    classifier,
    X_transformed: np.ndarray,
    feature_names: list[str],
    model_type: Literal["tree", "linear"] = "tree",
    max_samples: int = 500,
) -> shap.Explanation:
    """Compute SHAP values for the given classifier and preprocessed data.

    Parameters
    ----------
    classifier : Raw sklearn/xgb/catboost/lgbm classifier
    X_transformed : Preprocessed feature array (from transform_and_verify)
    feature_names : Column names in same order as X_transformed
    model_type : 'tree' for RF/XGB/CatBoost → TreeExplainer (fast, exact)
                 'linear' for LogisticRegression → LinearExplainer
    max_samples : Cap samples for performance (SHAP on full dataset is slow)

    Returns
    -------
    shap.Explanation object with .values, .data, .feature_names
    """
    # Subsample for performance if dataset is large
    if X_transformed.shape[0] > max_samples:
        idx = np.random.default_rng(42).choice(
            X_transformed.shape[0], size=max_samples, replace=False
        )
        X_sample = X_transformed[idx]
    else:
        X_sample = X_transformed

    X_df = pd.DataFrame(X_sample, columns=feature_names)

    if model_type == "tree":
        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer(X_df)
    elif model_type == "linear":
        # LinearExplainer uses a background dataset expectation
        explainer = shap.LinearExplainer(classifier, X_df)
        shap_values = explainer(X_df)
    else:
        raise ValueError(f"Unknown model_type: {model_type}. Use 'tree' or 'linear'.")

    # For binary classifiers that return 3D shap arrays (shape: n x features x 2),
    # select the positive class (index 1)
    if hasattr(shap_values, "values") and shap_values.values.ndim == 3:
        shap_values = shap.Explanation(
            values=shap_values.values[:, :, 1],
            base_values=shap_values.base_values[:, 1] if shap_values.base_values.ndim > 1
                        else shap_values.base_values,
            data=shap_values.data,
            feature_names=shap_values.feature_names,
        )

    assert shap_values.values.shape[1] == len(feature_names), (
        f"SHAP shape mismatch: {shap_values.values.shape[1]} vs {len(feature_names)} features"
    )

    return shap_values


def plot_summary_beeswarm(
    shap_values: shap.Explanation,
    model_name: str = "model",
    max_display: int = 20,
    save: bool = True,
) -> None:
    """Beeswarm plot: feature importance + direction of effect.

    Each dot = one sample. X-axis = SHAP value (impact on prediction).
    Color = feature value (red=high, blue=low).
    Features sorted by mean |SHAP| importance.
    """
    # SHAP beeswarm owns its own figure — pass plot_size, not ax
    shap.plots.beeswarm(shap_values, max_display=max_display, show=False, plot_size=(10, 7))
    fig = plt.gcf()
    fig.suptitle(f"SHAP Beeswarm — {model_name}", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    if save:
        _save(fig, f"shap_beeswarm_{model_name}")
    plt.close(fig)


def plot_summary_bar(
    shap_values: shap.Explanation,
    model_name: str = "model",
    max_display: int = 20,
    save: bool = True,
) -> None:
    """Bar plot of mean absolute SHAP values (global feature importance)."""
    fig, ax = plt.subplots(figsize=(9, 6))
    shap.plots.bar(shap_values, max_display=max_display, show=False, ax=ax)
    ax.set_title(f"SHAP Feature Importance — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, f"shap_bar_{model_name}")
    plt.close(fig)


def plot_dependence(
    shap_values: shap.Explanation,
    feature: str,
    interaction_feature: str | None = None,
    model_name: str = "model",
    save: bool = True,
) -> None:
    """Dependence plot: SHAP value vs feature value for one feature.

    Reveals monotonic/non-linear relationships.
    interaction_feature: color points by this second feature (auto if None).
    """
    shap.plots.scatter(
        shap_values[:, feature],
        color=shap_values[:, interaction_feature] if interaction_feature else shap_values,
        show=False,
    )
    fig = plt.gcf()
    fig.axes[0].set_title(f"SHAP Dependence: {feature} — {model_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save:
        _save(fig, f"shap_dependence_{feature}_{model_name}")
    plt.close(fig)


def plot_waterfall(
    shap_values: shap.Explanation,
    sample_idx: int,
    model_name: str = "model",
    save: bool = True,
) -> None:
    """Waterfall plot for a single prediction: shows how each feature
    pushes the prediction from the base value to the final output.

    Ideal for explaining individual churn predictions to stakeholders.
    """
    # SHAP waterfall owns its own figure
    shap.plots.waterfall(shap_values[sample_idx], show=False)
    fig = plt.gcf()
    fig.axes[0].set_title(
        f"SHAP Waterfall — {model_name} (sample #{sample_idx})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    if save:
        _save(fig, f"shap_waterfall_{model_name}_idx{sample_idx}")
    plt.close(fig)


def run_full_shap_analysis(
    fitted_pipeline,
    X_test: pd.DataFrame,
    model_name: str,
    model_type: Literal["tree", "linear"] = "tree",
    dependence_features: list[str] | None = None,
    waterfall_indices: list[int] | None = None,
) -> shap.Explanation:
    """End-to-end SHAP analysis: extract, compute, and plot all figures.

    Parameters
    ----------
    fitted_pipeline : Calibrated or uncalibrated sklearn Pipeline
    X_test : Test features (raw, before preprocessing)
    model_name : Used for titles and filenames
    model_type : 'tree' or 'linear'
    dependence_features : Features for dependence plots (default: top 3 by importance)
    waterfall_indices : Sample indices for waterfall plots (default: [0, 1, 2])
    """
    print(f"\nRunning SHAP analysis for {model_name}...")

    classifier, X_transformed, feature_names = extract_classifier_and_data(
        fitted_pipeline, X_test
    )
    shap_values = compute_shap_values(
        classifier, X_transformed, feature_names, model_type=model_type
    )

    print(f"SHAP values shape: {shap_values.values.shape}")

    plot_summary_beeswarm(shap_values, model_name=model_name)
    plot_summary_bar(shap_values, model_name=model_name)

    # Dependence plots
    if dependence_features is None:
        # Default to top 3 features by mean |SHAP|
        mean_abs = np.abs(shap_values.values).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:3]
        dependence_features = [feature_names[i] for i in top_idx]

    for feat in dependence_features:
        if feat in feature_names:
            plot_dependence(shap_values, feat, model_name=model_name)
        else:
            print(f"Warning: feature '{feat}' not in feature names — skipping dependence plot")

    # Waterfall plots
    if waterfall_indices is None:
        waterfall_indices = [0, 1, 2]
    for idx in waterfall_indices:
        if idx < shap_values.values.shape[0]:
            plot_waterfall(shap_values, idx, model_name=model_name)

    print(f"SHAP analysis complete for {model_name}")
    return shap_values
