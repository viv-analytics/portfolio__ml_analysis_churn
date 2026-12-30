# E-commerce Customer Churn

Which customers are likely to leave, whom is it worth contacting, and what does a contact change?

**The short version**

- Half of the well-known Kaggle table is a shifted copy of the other half. A random split therefore tests a model on customers that it has already seen, and PR-AUC rises from **0.92 to 0.97** without any better model.
- With one row per customer, tree models and TabPFN reach a PR-AUC of **0.89 to 0.91**. The data cannot tell them apart. A plain logistic regression reaches 0.69.
- The threshold for a contact follows from costs and not from an F1 score. With the assumed costs, XGBoost and CatBoost contact 17% to 18% of the customers and catch 85% to 88% of the leavers.
- A good churn score is **not** a good contact list. In a randomised e-mail test, ranking by uplift finds the customers who react, and ranking by risk does not.

![Pipeline. A customer table with hidden copies is reduced to one row per customer. Then follow validation, contact decision and explanation. Two more questions, uplift and time to the next order, use other open data.](diagrams/churn-pipeline.png)

Editable source: [`churn-pipeline.drawio`](diagrams/churn-pipeline.drawio)

---

## Question

An online shop wants to keep customers who are about to leave. That is really three questions:

1. **Who** is likely to leave? A prediction, with the [Kaggle churn data](https://www.kaggle.com/datasets/ankitverma2010/ecommerce-customer-churn-analysis-and-prediction).
2. **Whom does a contact change?** A causal question. The Kaggle data has no offers, so it cannot answer it. The [Hillstrom e-mail test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) can, because the e-mails were randomised.
3. **When** will a customer leave? The Kaggle data has no dates. [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) has the order history.

## Approach

### The hidden copy

Row *i* and row *i* + 2'815 describe the same customer: the tenure is one month higher, the cashback 25 higher, everything else including the label is equal. Removing exact repeats does not help, because the copies are not exact.

![PR-AUC of the same model under four validation schemes. 0.971 with all rows and a random split, 0.956 without exact repeats, 0.921 split by customer, 0.918 with one row per customer.](outputs/figures/leakage.png)

The project keeps the first row of each pair and drops the remaining repeats. 2'536 of 5'630 rows are left.

### Validation

- Six models, 5 × 5 folds, hyperparameters tuned **inside** each training part.
- Intervals with the correction of Nadeau and Bengio, because repeated folds share training data. Models are compared with paired differences on the same folds.
- No class weights and no resampling. Both distort probabilities, and the decision needs probabilities.
- CatBoost handles categories and missing values natively. TabPFN v2 is a pre-trained transformer for small tables that needs no tuning.

### Decision

A contact pays off if `probability × success rate × customer value > cost`. With an assumed value of 100, a cost of 5 and a success rate of 20%, the threshold is 0.25. Venn-Abers calibration ([`pyconformal`](https://github.com/valeman/pyconformal)) gives every customer a range instead of a single probability. It shows for whom the decision is not settled.

## Results

### Prediction

| Model | PR-AUC | 95% interval | Brier score | Log loss |
|---|---|---|---|---|
| Random forest | 0.912 | 0.886 to 0.938 | 0.045 | 0.173 |
| XGBoost | 0.900 | 0.870 to 0.931 | **0.040** | **0.151** |
| CatBoost | 0.899 | 0.857 to 0.940 | **0.040** | 0.155 |
| TabPFN v2 | 0.892 | 0.862 to 0.921 | 0.046 | 0.165 |
| Spline logistic | 0.752 | 0.714 to 0.791 | 0.075 | 0.260 |
| Logistic regression | 0.691 | 0.655 to 0.727 | 0.085 | 0.291 |

The first four do not differ clearly in PR-AUC. The probabilities of the random forest are too cautious (calibration slope 1.8), and its log loss is worse than that of XGBoost. For a decision based on costs, boosting is the better choice.

![Reliability of CatBoost, TabPFN and the spline model. All lie close to the diagonal, with too low predictions in the middle for the first two.](outputs/figures/reliability.png)

### Contact decision

| Model | Contacted | Precision | Recall | Profit per 1'000 customers |
|---|---|---|---|---|
| XGBoost | 17.8% | 82% | 88% | 2'023 |
| CatBoost | 16.8% | 84% | 85% | 1'983 |
| Logistic regression | 23.0% | 53% | 74% | 1'296 |
| Contact everyone | 100% | 17% | 100% | −1'680 |

- The profit curve is flat around the threshold, so its exact position matters little.
- The Venn-Abers range includes the threshold for 29 of 2'536 customers (1.1%). For all others, the whole range lies on one side. The range covers the calibration only, not the choice of the model.
- **The success rate matters more than the model.** At 10% success, the profit falls from 1'983 to 582. At 5%, no contact is worth its cost. This number must come from an experiment.

![Demo. Sliders for customer value, contact cost and success rate on the left, contacted customers, leavers reached and profit on the right, and the contact list below.](outputs/figures/demo.png)

The demo recalculates the decision for other values, costs and success rates. It uses the stored predictions, so it needs no Kaggle token.

![Profit by threshold, flat between 0.1 and 0.5 for CatBoost.](outputs/figures/profit_curve.png)

### What drives the prediction

Tenure dominates. In the first month or before it, 49% of the customers leave, later about 7%. A complaint raises the share from 11% to 31%, so most customers who complain stay. SHAP values explain the model and not the cause of churn.

![SHAP importance, led by tenure and complaints, and the SHAP value of tenure, which falls steeply in the first two months.](outputs/figures/shap.png)

### Whom does a contact change?

In the Hillstrom test (42'693 customers, women's e-mail against no e-mail), the e-mail brings 4.5 more visits per 100 customers (95% interval 3.9 to 5.2).

- Ranked by **predicted uplift**, the first three fifths gain 5.7 to 7.6 points, the last two only 1.0 and 1.8.
- Ranked by **risk** of not visiting, all fifths gain about the same.
- The difference in AUTOC is 2.3 points (95% interval 1.2 to 3.2).

![Extra visits by fifth of customers. The uplift ranking separates strong from weak reactions, the risk ranking does not.](outputs/figures/uplift.png)

### When does a customer leave?

A discrete-time hazard model predicts the time to the next order for 4'338 customers on 1 June 2011. Customers without a new order count as unfinished observations and not as lost.

| No order within 90 days | ROC-AUC | 95% interval |
|---|---|---|
| Spline hazard model | 0.799 | 0.784 to 0.815 |
| Boosted hazard model | 0.800 | 0.785 to 0.815 |
| Days since the last order | 0.747 | 0.731 to 0.760 |

![Share of customers without a new order over 180 days, predicted and observed, and reliability at 90 days.](outputs/figures/survival.png)

## Limits

- The Kaggle data is a single snapshot without dates. Its origin and the definition of churn are not documented, and the shifted copy raises doubts about the rest. A model trained on it is a demonstration.
- Tenure and churn share a clock: a customer who left early cannot have a long tenure.
- Value, cost and success rate are assumptions.
- Profit assumes the same success rate for everyone. The uplift example shows that this is unlikely.
- Uplift and survival use other shops. The method transfers, the numbers do not.
- `pyconformal` is a young package and may still change, so its version is pinned.

---

## How to run

Python 3.12 or newer, [uv](https://docs.astral.sh/uv/) and a Kaggle API token.

```bash
uv sync
uv run pytest
uv run python -m churn.run_validation   # out-of-fold predictions, about 10 minutes
uv run jupyter lab                      # notebooks 01 to 06
uv run --extra app streamlit run streamlit_app.py   # demo: whom to contact
```

The out-of-fold predictions are part of the repository, so the notebooks also run without the validation step. TabPFN is optional: `uv sync --extra tabpfn` and `uv run python -m churn.run_validation "TabPFN v2"`.

| Notebook | Content |
|---|---|
| `01_eda` | Hidden copies, missing values, first look |
| `02_validation` | Effect of the leak, six models, calibration |
| `03_decision` | Threshold, profit, Venn-Abers, sensitivity |
| `04_explanation` | SHAP values |
| `05_uplift` | Randomised e-mail test, uplift against risk |
| `06_survival` | Time to the next order |

## References

- Grinsztajn, Oyallon, Varoquaux (2022). Why do tree-based models still outperform deep learning on tabular data? *NeurIPS*.
- Hollmann et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637.
- Nadeau, Bengio (2003). Inference for the generalization error. *Machine Learning* 52.
- Vovk, Petej (2014). Venn-Abers predictors. *UAI*.
- Kennedy (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics* 17.
- Yadlowsky et al. (2025). Evaluating treatment prioritization rules via rank-weighted average treatment effects. *JASA* 120.

## License

This project is licensed under a custom Personal Use License.

**You are free to:**
- Use the code for personal or educational purposes
- Publish your own fork or modified version on GitHub with attribution

**You are not allowed to:**
- Use this code or its derivatives for commercial purposes
- Resell or redistribute the code as your own product
- Remove or change the license or attribution

For any use beyond personal or educational purposes, please contact the author for written permission.
