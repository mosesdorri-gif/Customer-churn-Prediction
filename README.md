# Customer Churn Prediction

Predicting which bank customers are about to leave, so a retention team can contact them first.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mosesdorri-gif/Customer-churn-Prediction/blob/main/churn_modelling.ipynb)
[![Live demo](https://img.shields.io/badge/live%20demo-churn%20risk%20explorer-1240e0)](https://mosesdorri-gif.github.io/Customer-churn-Prediction/web-demo/)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipelines-f7931e)
![CatBoost](https://img.shields.io/badge/CatBoost-tuned-ffcc00)

The project compares six tuned classifiers on 80,000 bank customers using leak-free scikit-learn pipelines, stratified cross-validation, hyperparameter search, decision-threshold tuning and statistical tests. A rework of the feature encoding cut the model matrix from about 3,300 columns to about 60 and made the notebook roughly 5× faster, with no loss of accuracy.

**Headline result:** all six models reach a test ROC-AUC of 0.848 to 0.855. Tuning the decision threshold raised churner recall from about 31% to about 67% for the best-calibrated models, which matters far more than which model is picked.

**Try it:** the [churn risk explorer](https://mosesdorri-gif.github.io/Customer-churn-Prediction/web-demo/) runs the tuned logistic regression (test ROC-AUC 0.854) in your browser. Move the sliders for a customer's activity, balance, income and tenure, and see the churn probability, the verdict at the tuned threshold, and what drives it.

[![Churn risk explorer web demo](docs/web_demo.png)](https://mosesdorri-gif.github.io/Customer-churn-Prediction/web-demo/)

---

## Contents

- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Key findings](#key-findings)
- [Business impact](#business-impact)
- [Optimization](#optimization)
- [Interactive app](#interactive-app)
- [How to run](#how-to-run)
- [Project structure](#project-structure)
- [Next steps](#next-steps)

---

## Dataset

| | |
|---|---|
| Rows | 80,000 customers |
| Columns | 25 (demographics, balances, income, product holdings, activity dates, engagement, loyalty and risk scores) |
| Target | `exit` (1 = customer churned) |
| Churn rate | ~18.5%, so a model that always says "stays" is already ~81.5% accurate |
| Split | 85% train / 15% test (12,000 rows), stratified on `exit` |

The dataset (`bank_churn_dataset.csv`) is not included in this repository. The notebooks read it from Google Drive at `/content/drive/MyDrive/Datasets/bank_churn_dataset.csv`.

## Approach

**1. Exploratory analysis and univariate tests.** Mann-Whitney U tests and single-feature ROC-AUC for numeric columns, χ² tests and Cramér's V for categorical ones. With 80k rows almost everything is "significant", so effect sizes are what get read.

**2. Feature engineering.** The original notebook one-hot encoded every text column, including dates and full addresses, which produced ~3,300 sparse columns. Instead:
- dates become `account_age_days`, `days_since_active`, `created_year` and `created_month`
- the address is reduced to its district
- skewed money columns are log-transformed, and a `balance_to_income` ratio is added
- names and other identifiers are dropped

**3. Leak-free pipelines.** All learned preprocessing lives inside a `Pipeline` + `ColumnTransformer`, so each CV fold fits its own scaler and encoder. Logistic regression gets scaled numerics and one-hot categoricals (rare levels grouped). Tree models get raw numerics and ordinal-encoded categoricals. CatBoost encodes categoricals natively.

**4. Six models, each tuned with stratified CV**, optimizing PR-AUC (better suited than accuracy to an imbalanced target):

| Model | Search |
|---|---|
| Logistic Regression | `GridSearchCV` |
| Decision Tree | `GridSearchCV` |
| Random Forest | `HalvingGridSearchCV` |
| HistGradientBoosting | `HalvingGridSearchCV`, early stopping |
| XGBoost | `HalvingGridSearchCV` |
| CatBoost | `HalvingGridSearchCV`, early stopping |

Class weighting (`class_weight`, `scale_pos_weight`, `auto_class_weights`) is part of each grid, so the search decides whether re-weighting churners helps.

**5. Model comparison.** Every tuned model is re-scored on the same repeated stratified folds, and the top model is compared with the others using the Nadeau–Bengio corrected resampled t-test.

**6. Threshold tuning.** The 0.5 cut-off is replaced by the threshold that maximizes F1 on out-of-fold training predictions. The test set is never used to choose it.

**7. Final evaluation on the held-out test set.** ROC-AUC, PR-AUC, F1, precision, recall, accuracy, balanced accuracy, MCC, Brier score and log loss, plus calibration curves, McNemar's test, paired bootstrap confidence intervals, AIC/BIC for logistic regression, permutation importance, error analysis and a time/space complexity section with measured scaling.

## Results

Held-out test set, 12,000 customers. Threshold-independent metrics first:

| Model | ROC-AUC | PR-AUC | Brier ↓ | Log loss ↓ |
|---|---|---|---|---|
| Logistic Regression | **0.8545** | **0.5438** | **0.1091** | **0.3358** |
| XGBoost | 0.8539 | 0.5386 | 0.1657 | 0.4733 |
| CatBoost ⭐ | 0.8538 | 0.5386 | 0.1094 | 0.3366 |
| Random Forest | 0.8536 | 0.5343 | 0.1545 | 0.4470 |
| HistGradientBoosting | 0.8534 | 0.5360 | 0.1661 | 0.4740 |
| Decision Tree | 0.8484 | 0.5132 | 0.1109 | 0.3417 |

⭐ CatBoost was selected as the final model by mean cross-validated PR-AUC, before the test set was used.

**At the default 0.5 threshold:**

| Model | Precision | Recall | F1 | Accuracy | Balanced acc. | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.639 | 0.319 | 0.426 | 0.845 | 0.640 | 0.376 |
| XGBoost | 0.389 | 0.841 | 0.532 | 0.734 | 0.775 | 0.434 |
| CatBoost | 0.614 | 0.311 | 0.413 | 0.841 | 0.634 | 0.358 |
| Random Forest | 0.402 | 0.800 | 0.535 | 0.750 | 0.769 | 0.432 |
| HistGradientBoosting | 0.388 | 0.840 | 0.531 | 0.733 | 0.775 | 0.433 |
| Decision Tree | 0.608 | 0.288 | 0.390 | 0.838 | 0.623 | 0.340 |

**At the tuned threshold (max F1 on out-of-fold predictions):**

| Model | Precision | Recall | F1 | Accuracy | Balanced acc. | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.443 | 0.697 | 0.542 | 0.788 | 0.752 | 0.431 |
| XGBoost | 0.434 | 0.728 | **0.544** | 0.780 | **0.760** | **0.435** |
| CatBoost | 0.452 | 0.671 | 0.540 | 0.794 | 0.746 | 0.427 |
| Random Forest | 0.434 | 0.718 | 0.541 | 0.781 | 0.756 | 0.431 |
| HistGradientBoosting | 0.433 | 0.725 | 0.542 | 0.779 | 0.758 | 0.432 |
| Decision Tree | 0.454 | 0.664 | 0.539 | 0.796 | 0.744 | 0.426 |

For comparison, the original notebook reached 0.858 ROC-AUC on a single train/test split with no tuning or cross-validation. That number came from one split with no uncertainty estimate, so it isn't directly comparable to the cross-validated, held-out figures above.

## Key findings

**1. The models are effectively tied.** The top five models are within 0.0011 ROC-AUC of each other on 12,000 test rows, well inside sampling noise. Even the single decision tree is only 0.006 behind. The signal in this data is captured equally well by a linear model and by boosted trees, so choosing between them should rest on calibration, simplicity and cost rather than ranking.

**2. The threshold matters more than the model.** At 0.5, the unweighted models (Logistic Regression, CatBoost, Decision Tree) catch only 29–32% of churners. With the tuned threshold they catch 66–70%, F1 rises from ~0.41 to ~0.54 and MCC from ~0.36 to ~0.43. After tuning, all six models land within 0.005 F1 and 0.009 MCC of each other.

**3. Calibration differs, and it explains the 0.5-threshold results.** The models whose search chose class re-weighting (XGBoost, HistGradientBoosting, Random Forest) already have ~80–84% recall at 0.5, because re-weighting pushes every probability upward. The cost is calibration: their Brier score is 0.155–0.166 against ~0.109 for the unweighted models. If the scores are used as real probabilities (for expected-loss calculations or ranking budgets), Logistic Regression or CatBoost is the better choice.

**4. Accuracy is misleading here.** Predicting "no churn" for everyone already scores ~81.5%. The 0.5-threshold logistic regression looks best on accuracy (84.5%) while missing two-thirds of churners. The tuned models score lower accuracy (78–80%) and are far more useful. Balanced accuracy, PR-AUC, F1 and MCC are the metrics to read.

**5. CV selection and test ranking disagree, and that's expected.** CatBoost won on cross-validated PR-AUC, while Logistic Regression scored best on the test set (0.8545 vs 0.8538 ROC-AUC). With differences this small, the ranking can flip on any one sample. The model was chosen on CV and the test set was used once to report results, which is the honest protocol. Given the tie, Logistic Regression is a reasonable production choice: it is as accurate, best calibrated, cheapest and fully interpretable.

**6. Possible leakage in `risk_score`.** `risk_score` carried about 75% of the gradient-boosting feature importance in the original run. It, `risk_segment` and `cluster_group` look like outputs of another model or segmentation. If they were computed with knowledge of churn, or after the customer left, the scores above are optimistic and the model would underperform on new customers. This is unconfirmed. Set `DROP_SUSPECT_FEATURES = True` to rerun without these columns and measure how much performance depends on them.

**Practical takeaway:** the tuned CatBoost model contacts ~2.2 customers for each real churner (precision 0.45) and finds two out of three churners (recall 0.67). If retention outreach is cheap, lowering the threshold further trades precision for more recall.

## Business impact

Section 14b of the notebook turns the model into decisions a retention team can use.

**1. Who to call: lift and cumulative gains.** Customers are ranked by predicted risk, and the notebook reports the
share of all churners reached by calling the riskiest 5%, 10%, 20%, 30% and 50%, and the lift over random calling.

**2. What it's worth: cost-benefit.** Every contact costs an offer, and every saved churner keeps their value. With
editable assumptions (default: customer value 5M VND, offer cost 200k VND, 30% of contacted churners saved), a
contact pays off when the churn probability is above 200k ÷ (30% × 5M) ≈ **13%**. That is well below the F1-optimal
thresholds of 26–28%, so when offers are cheap relative to customer value, the bank should contact more customers
than F1 suggests. The notebook picks the profit-maximising threshold on out-of-fold training predictions, reports
the test-set profit per 10,000 customers against "contact everyone" and the F1 threshold, and shows how the answer
changes with the save rate and offer cost.

**3. What to change: churn drivers.** From the tuned logistic regression on the real data (odds ratios, other
features held fixed):

| Driver | Effect on churn odds | What the bank can do |
|---|---|---|
| Priority segment | ≈ 0.24× the average segment; Mass and Emerging ≈ 1.8–2.0× | Target Mass and Emerging; test whether upgrade paths reduce churn |
| Mobile-only vs offline customers | mobile ≈ 2.5× the odds of offline | Retention offers and service quality in the app matter most |
| Managers and small business owners | ≈ 0.4–0.5× the average occupation | Low priority for retention spend |
| Income, balance (+1 SD) | 0.60×, 0.67× | Not actionable; use for targeting and customer value |
| Tenure (+1 SD ≈ 1.3 years) | 0.76× | New customers are most at risk: first-year onboarding |
| Number of services (+1 SD ≈ 2) | 0.79× | Cross-sell a second and third product |
| Active member; transaction this month | 0.79× each | Activation campaigns for dormant accounts |
| Engagement score (+1 SD ≈ 23 points) | 0.81× | Engagement nudges |
| `risk_score` (+1 SD) | 1.68×, the strongest driver | Not actionable, and possibly leaked (see Key findings) |

These are associations, not proven causes. The right way to confirm a lever is a retention campaign with a random
hold-out group that gets no offer.

## Optimization

The original notebook took almost 9 minutes for four untuned models on one split. Profiling showed the encoding, not the models, was the bottleneck.

| # | Change | Effect |
|---|---|---|
| 1 | Engineered date and district features instead of one-hot encoding every date and address | ~3,300 sparse columns → ~60 (28 raw features). Removed a ~2 GB dense matrix. Better generalization, since a model can't learn from "21/09/2024" as a category |
| 2 | `HistGradientBoostingClassifier` instead of `GradientBoostingClassifier` | ~65× faster per fit, same algorithm family |
| 3 | Preprocessing inside pipelines | Fixes scaler leakage across CV folds. Trees no longer get scaled |
| 4 | `n_jobs=-1` on searches and CV, models single-threaded | Uses every core without oversubscription |
| 5 | Successive-halving search for the expensive models | ~87% fewer full-data fits |
| 6 | `FAST_MODE` (randomized candidates, 3-fold CV) | Test ROC-AUC within 0.001 of full mode for every model |
| 7 | Early stopping for CatBoost and HistGradientBoosting | ~2.4× faster CatBoost search, same accuracy |
| 8 | One CV pass reused for per-fold scores and threshold tuning | Each model cross-validated once instead of twice |
| 9 | Vectorized bootstrap | ~12× faster confidence intervals |

**Runtime** (measured on a 4-core machine using a synthetic dataset with the same schema and size; free Colab has 2 cores, so expect roughly double):

| Version | Runtime |
|---|---|
| Original: 4 untuned models, one split | 8.7 min |
| Improved, full mode: 6 models, full grid search, 5×2 repeated CV, all studies | 10.7 min |
| Improved, `FAST_MODE` (default): 6 tuned models, 3-fold CV, all stats | **3.5 min** (~7 min on free Colab) |

So the notebook now does far more (tuning and CV for six models plus statistical tests) in less than half the original time.

## Interactive app

There are two ways to explore the model one customer at a time.

**In the browser, nothing to install.** [`web-demo/index.html`](https://mosesdorri-gif.github.io/Customer-churn-Prediction/web-demo/) is a single HTML file that runs the tuned
logistic regression (the best model on test ROC-AUC, and the best calibrated) directly in the page. It applies the
notebook's feature engineering in JavaScript, shows each input's contribution to the log-odds, and sweeps any input
to show where the verdict flips. The model is stored as plain coefficients in
[`web-demo/churn_model_web.json`](web-demo/churn_model_web.json), written by the notebook's last cell, which also
checks that the exported numbers reproduce scikit-learn's `predict_proba` exactly. To rebuild the page after
re-running the notebook, replace `__MODEL__` in `web-demo/template.html` with the contents of that file.

**Streamlit app, with the CatBoost model.** `app/` loads the final CatBoost model
(`app/models/churn_model.joblib`, exported by the notebook) and explains each prediction with exact SHAP values.

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

| Prediction and SHAP explanation | What-if: sweep one input |
|---|---|
| ![Streamlit app: prediction](app/screenshot_prediction.png) | ![Streamlit app: what if](app/screenshot_whatif.png) |

See [app/README.md](app/README.md) for training a model without the notebook, a synthetic-data demo mode, and
deploying to Streamlit Community Cloud or Hugging Face Spaces.

Both model files store aggregates only (coefficients, category names, value ranges), never customer rows.

## How to run

**Google Colab (recommended)**

1. Upload `bank_churn_dataset.csv` to Google Drive at `MyDrive/Datasets/bank_churn_dataset.csv`.
2. Open `churn_modelling.ipynb` in Colab ([direct link](https://colab.research.google.com/github/mosesdorri-gif/Customer-churn-Prediction/blob/main/churn_modelling.ipynb)).
3. Run all cells. The notebook mounts Drive and installs CatBoost automatically (Colab ships XGBoost already).

**Configuration** (first code cell):

| Flag | Default | Effect |
|---|---|---|
| `FAST_MODE` | `True` | Randomized search over the same grids, 3-fold CV, skips timing studies. Set `False` for full grids and 5×2 repeated CV for final numbers |
| `QUICK` | `False` | Tiny grids, for editing and debugging only |
| `DROP_SUSPECT_FEATURES` | `False` | Drops `risk_score`, `risk_segment` and `cluster_group` to test the leakage concern |
| `SEARCH_METRIC` | `"average_precision"` | Metric optimized by every search (PR-AUC) |

**Locally**

```bash
pip install numpy pandas scikit-learn xgboost catboost statsmodels scipy matplotlib seaborn joblib
export CHURN_DATA=/path/to/bank_churn_dataset.csv
jupyter notebook churn_modelling.ipynb
```

## Project structure

```
customer-churn-prediction/
├── churn_modelling.ipynb             # main notebook: tuned, cross-validated, optimized, with model exports
├── app/                              # Streamlit app (CatBoost + SHAP)
│   ├── streamlit_app.py
│   ├── churn_features.py             # feature engineering shared with the notebook
│   ├── train_demo_model.py           # train a model file without the notebook
│   ├── make_synthetic_churn_data.py  # synthetic data with the real schema, for demos and tests
│   └── models/churn_model.joblib     # final CatBoost model, exported by the notebook
├── web-demo/                         # browser version (logistic regression, no server)
│   ├── index.html
│   ├── template.html
│   ├── churn_model_web.json
│   └── export_web_model_cell.py      # the notebook's export cell, standalone
├── docs/                             # README images
└── README.md
```

Main notebook sections: setup → data loading → EDA and univariate tests → feature engineering and leakage check → split and pipelines → model grids → grid search with CV → repeated-CV comparison and corrected t-test → threshold tuning → test-set evaluation, McNemar and bootstrap → AIC/BIC → feature importance → error analysis → computational complexity → business impact (lift, cost-benefit, drivers) → timing summary and model exports for the app and the web demo.

## Next steps

- **Resolve the `risk_score` question** with the data owner, and report results with and without the suspect features.
- **Real campaign economics.** Replace the assumed customer value, offer cost and save rate in section 14b with figures from the bank, and validate the save rate with a hold-out test.
- **Calibration.** Apply isotonic or Platt calibration to the re-weighted boosters, or keep the well-calibrated models.
- **Time-based validation.** Train on earlier customers and test on later ones, to check the model holds up over time.
- **Ensembling.** A simple average of Logistic Regression and CatBoost may add a little, though the tie suggests the ceiling is in the features, not the model.
- **Deployment.** The web demo and Streamlit app cover interactive use; a small API or batch-scoring job would cover production scoring.
