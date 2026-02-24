# Lessons Learned

## sklearn Version Compatibility (Critical)

### sklearn 1.6+: CalibratedClassifierCV(cv='prefit') removed
- `CalibratedClassifierCV(cv='prefit')` was removed in sklearn 1.6
- Solution: implement `CalibratedPipeline(BaseEstimator, ClassifierMixin)` manually
- Must inherit from both `BaseEstimator` AND `ClassifierMixin` (in that order for sklearn 1.8 MRO)
- Fitted attributes must use trailing underscore: `calibrator_` not `_calibrator`
- Must set `self.classes_ = np.array([0, 1])` in `fit()`

### sklearn 1.8: __sklearn_tags__ requirement
- Custom classifiers must inherit from both `BaseEstimator` and `ClassifierMixin`
- The `__init__` params must match exactly: `self.pipeline = pipeline` not `self._pipeline`
- sklearn serializes `__init__` param names for `get_params()` — trailing underscore in `__init__` breaks it

### CalibrationDisplay.from_estimator vs from_predictions
- `from_estimator` calls `is_classifier()` which fails on custom wrapper classes
- Always use `from_predictions(y_true, y_prob, ...)` to bypass sklearn's classifier validation
- Add `strategy="quantile"` for equal-sample bins (more stable with imbalanced data)
- Add `ref_line=False` to suppress the auto "Perfectly calibrated" legend entry

## ML Pipeline Patterns
- Always use 3-way splits (train/cal/test) when calibrating models — prevents leakage into evaluation
- For imbalanced data: prefer class_weight/scale_pos_weight + threshold tuning over SMOTE
- Proper scoring rules (Brier, LogLoss) are superior to accuracy for probabilistic classifiers
- scale_pos_weight for XGBoost must be computed from y_train, not hardcoded

## Beta Calibration (Kull et al. 2017)
- Better than isotonic for tree models: allows asymmetric correction of both ends of probability range
- Fits logistic regression on [log(p), log(1-p)] — two independent parameters vs Platt's one
- Use high C (1e6) to minimize regularization — calibration sets are small, we want expressiveness
- Platt scaling (sigmoid) is still fine for LogReg since it's already roughly calibrated

## CatBoost + Sklearn Pipeline
- CatBoost has native categorical handling, but wrapping in ColumnTransformer maintains uniform API
- Always set verbose=0 for CatBoost in pipelines to suppress iteration logging

## SHAP Compatibility
- TreeExplainer needs raw classifier, not a Pipeline — must unwrap via pipeline.named_steps['classifier']
- For CalibratedPipeline: unwrap via `calibrated.pipeline.named_steps['classifier']`
- LinearExplainer is appropriate for LogisticRegression (much faster than KernelExplainer)
- `shap.plots.beeswarm()` does NOT support `ax=` parameter — let SHAP own the figure, use `plt.gcf()`
- Same issue with `shap.plots.waterfall()` and `shap.plots.scatter()` — always use `plt.gcf()`

## Data Quality
- Always inspect categorical cardinality: 'CC' and 'Cash on Delivery' were duplicate labels in PaymentMode
- CityTier (1=metro, 2=mid, 3=small) is ordinal — treat as numeric not categorical OHE

## Scoring
- PR-AUC (average_precision) is better than ROC-AUC for imbalanced classification (rare positive class)
- Brier Skill Score normalizes against naive climatology baseline — more interpretable than raw Brier score
- ECE measures calibration quality: lower is better, near-diagonal reliability curve is ideal
