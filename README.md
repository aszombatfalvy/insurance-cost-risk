# Insurance Cost and Risk Modeling

Predicting a health insurance member's **annual medical cost** (regression) and whether they are **high risk** (classification) from demographics, health measures, utilization history, and plan details.

**Tools:** Python, pandas, scikit-learn pipelines, Gradient Boosting, Random Forest, Ridge/Lasso, Logistic Regression, SVM, KNN, SciPy (ANOVA), matplotlib, seaborn

## The question
Insurers price plans and plan care management around two things: how much a member is likely to cost, and whether they are likely to need intensive care. This project builds one model for each and asks which member characteristics drive them.

## Data
- 10,000 members, 49 columns (demographics, BMI, smoking, blood pressure, LDL, HbA1c, chronic conditions, visits and hospitalizations, procedures, plan type, network tier, deductible)
- Targets: `annual_medical_cost` (dollars) and `is_high_risk` (0/1; 37% high risk)
- Missing values in `alcohol_freq` (30%), `deductible`, `education`, `bmi`, `proc_imaging_count`, and `visits_last_year`
- The dataset (`insurance.csv`) was provided by the course for this assignment, so it is not included in this repo. To run the notebook, place a copy in `data/`.

## Approach
1. **EDA.** Cost is strongly right-skewed, so the regression target was log-transformed.

   ![Target distributions](images/target_distributions.png)

2. **Feature selection.** Dropped ID and redundant columns, removed one of each highly correlated pair (`household_size`/`dependents` r = 0.89, `hospitalizations`/`days_hospitalized` r = 0.88), dropped plan features with near-zero correlation, and combined procedure counts into `total_procedures`. ANOVA tested the categorical features.
3. **Preparation after the train/test split** (70/30, stratified on risk) to avoid leakage: imputation (an Unknown category, mode, or median), one-hot encoding for nominal features, and ordered mappings for ordinal features.
4. **Models.** Compared six regressors and five classifiers against a baseline with 3-fold cross-validation, then tuned the top three of each with grid or randomized search.

## Results

**Cost (regression).** Tuned Gradient Boosting was best, but cost proved hard to predict from these features.

| Model | Test R² (log cost) | RMSE | MAE |
|---|---|---|---|
| Baseline (predict the mean) | 0.00 | – | – |
| Gradient Boosting (tuned) | **0.21** | $3,505 | $1,831 |

The residuals show the model underestimates the most expensive members, with misses of up to about $47,700.

![Residuals](images/residuals.png)

**Risk (classification).** Tuned Gradient Boosting reached 99.5% accuracy, an F1 of 0.99, and a ROC AUC of 0.9998 on the test set (baseline accuracy: 63%).

![Confusion matrix and ROC curve](images/confusion_roc.png)

**What drives each target.** Chronic condition count, prior hospitalizations, smoking, and age drive cost. Risk is almost entirely age, chronic condition count, and smoking.

![Feature importance](images/feature_importance.png)

## What I learned
- **A near-perfect score is a question, not a win.** Three features carry nearly all of the risk model's importance, which suggests `is_high_risk` was assigned by a rule built from those features. The model is learning the rule, not predicting future risk. With real data, I would confirm how the label is defined before trusting a score like this.
- **Modest R² can still be honest.** Medical cost has a long tail driven by rare, expensive events. The cost model is useful for ranking members, not for pricing individuals.
- Preparing the data after the split, and comparing against a simple baseline, kept the evaluation fair.

## Repository
```
insurance_cost_risk.ipynb   full analysis with outputs
images/                     figures used in this README
data/                       put insurance.csv here (not included)
requirements.txt
```

## Run it
```
pip install -r requirements.txt
jupyter notebook insurance_cost_risk.ipynb
```

*Final project for DATA 400, B.S. Data Analytics, Franklin University.*
