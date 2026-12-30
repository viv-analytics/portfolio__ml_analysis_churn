# Lessons learned

## Data
- Look for near copies and not only for exact ones. Here row *i* and row *i* + 2'815 are the same customer one month later, and `drop_duplicates` does not find them.
- A score that is much better than the cross-validation score of comparable data is a reason to search for a leak.
- 'CC' and 'Credit Card', 'COD' and 'Cash on Delivery' are the same payment modes.

## Validation
- Keep all rows of one customer on one side of every split.
- Tune inside each training part. A single test split of about 500 customers is too small to compare four good models.
- The folds of a repeated cross-validation overlap, so a naive standard error is too small.

## Probabilities
- Class weights and `scale_pos_weight` distort the probabilities. Leave them out and choose the threshold from costs.
- Compare calibrated and uncalibrated models with a proper score. A small calibration error alone proves nothing, because a constant prediction reaches it too.

## Tools
- Give LightGBM and CatBoost a fixed number of threads when folds run in parallel. Otherwise they slow each other down.
- `shap` is not needed for CatBoost: `get_feature_importance(type="ShapValues")` returns the same values.
