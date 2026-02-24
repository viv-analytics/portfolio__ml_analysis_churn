# E-commerce Customer Churn ML Project — Task Tracker

## Implementation Checklist

### Phase 1: Setup
- [x] Update pyproject.toml with all dependencies
- [x] Create directory structure
- [x] `uv pip install -e .` — install editable package

### Phase 2: Source Modules
- [x] `src/churn/__init__.py`
- [x] `src/churn/config.py` — paths, constants, column taxonomy
- [x] `src/churn/data_loader.py` — download, load, validate, split
- [x] `src/churn/eda.py` — plot helpers
- [x] `src/churn/preprocessing.py` — ColumnTransformer pipeline
- [x] `src/churn/models.py` — MODEL_REGISTRY, PARAM_GRIDS, train/calibrate/save
- [x] `src/churn/evaluation.py` — proper scoring rules, ECE, plots
- [x] `src/churn/shap_analysis.py` — SHAP explainability

### Phase 3: Notebooks
- [x] `notebooks/01_eda.ipynb`
- [x] `notebooks/02_preprocessing.ipynb`
- [x] `notebooks/03_modeling.ipynb`
- [x] `notebooks/04_evaluation_shap.ipynb`

### Phase 4: Verification
- [x] `python -c "import churn; print('ok')"`
- [x] `df = load_raw(); assert df.shape[0] > 5000`
- [x] Preprocessing: no nulls after transform
- [x] Split sizes: train + cal + test == total
- [x] Post-tuning: XGB PR-AUC > 0.75 (achieved 0.981)
- [x] Reliability diagrams near diagonal after calibration
- [x] SHAP shapes correct (500, 27)

### Phase 5: Improvements
- [x] PaymentMode normalization: 'CC'→'Credit Card', 'Cash on Delivery'→'COD'
- [x] CityTier moved from CATEGORICAL_COLS to NUMERIC_COLS (ordinal)
- [x] XGBoost scale_pos_weight computed dynamically from y_train (was hardcoded to 4)
- [x] CalibrationDisplay strategy='quantile' for equal-sample bins
- [x] Beta calibration replacing isotonic for tree models (Kull et al. 2017)
- [x] Calibration plot legend deduplication (ref_line=False + single manual diagonal)

## Review

### Final Test-Set Results (all calibrated models)
| Model | PR-AUC | ROC-AUC | BSS | ECE |
|---|---|---|---|---|
| CatBoost | 0.9833 | 0.9944 | 0.9047 | 0.0172 |
| XGBoost | 0.9817 | 0.9924 | 0.8857 | 0.0188 |
| RandomForest | 0.9731 | 0.9920 | 0.8533 | 0.0134 |
| LogReg | 0.6792 | 0.8817 | 0.3630 | 0.0483 |

### Top SHAP Features (CatBoost)
Complain, Tenure, CashbackAmount, SatisfactionScore

### Key Design Decisions
- 3-way stratified split (70/10/20) prevents calibration leakage
- Beta calibration for tree models; sigmoid (Platt) for LogReg
- PR-AUC as primary tuning metric (better for class imbalance)
- CityTier as ordinal numeric, not one-hot encoded
