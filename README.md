# Customer Churn Prediction: End-to-End ML Pipeline

Predicts which telecom customers are likely to cancel, so a retention team can contact them before they leave. The project runs from raw CSV to an interactive web app: validated data, engineered features, a fair cross-validated comparison of four models, experiment tracking with MLflow, and a Streamlit demo.

**Stack:** Python · pandas · pandera · scikit-learn · XGBoost · MLflow · Streamlit · pytest

---

## Results

5-fold stratified cross-validation on the training set (5,634 customers, 26.5% churn). Every model uses the same preprocessing pipeline and the same folds, so the comparison is fair.

| Model | PR-AUC | ROC-AUC | Brier score ↓ |
|---|---|---|---|
| **Logistic regression** (selected) | **0.669 ± 0.017** | **0.849 ± 0.012** | 0.162 |
| Random forest | 0.662 ± 0.024 | 0.848 ± 0.010 | 0.157 |
| XGBoost | 0.660 ± 0.022 | 0.845 ± 0.011 | 0.159 |
| Baseline (predicts the churn rate) | 0.265 | 0.500 | 0.195 |

- **PR-AUC is the main metric.** Only about 1 in 4 customers churns, so accuracy is misleading: predicting "no churn" for everyone already scores 73%. PR-AUC measures how well the model ranks the customers who actually leave.
- **The simplest model won.** Logistic regression matched the tree ensembles within one standard deviation. It is also faster and easier to explain to a business audience, so it was selected and retrained on the full training set.
- **2.5× better than the baseline.** The no-skill baseline scores 0.265 PR-AUC.

Full numbers: [reports/cv_results.csv](reports/cv_results.csv).

## Key findings from the data

These come from the training set only. The test set is held out for final evaluation.

1. **Contract type is the strongest signal.** Month-to-month customers churn at 43%, compared with 11% on one-year contracts and 3% on two-year contracts.
2. **The first six months are the riskiest.** New customers churn at 52%, compared with 20% for everyone else.
3. **Month-to-month fiber customers are the highest-risk segment.** 55% of these 1,707 customers churn.
4. **Payment method matters.** Customers paying by electronic check churn at 46%, about three times the rate of customers on automatic payment (15–16%).
5. **Most lost revenue comes from one segment.** Month-to-month customers account for 87% of the monthly revenue lost to churn.

## How it works

```
data/raw/*.csv
   │  src/data.py      load → clean → validate (pandera schema) → stratified 80/20 split
   ▼
data/processed/{train,test}.parquet
   │  src/features.py  feature engineering + scaling + one-hot, as one sklearn Pipeline
   │  src/train.py     5-fold CV of 4 models → MLflow logging → retrain best on all training data
   ▼
models/best_model.joblib  ──►  app.py (Streamlit demo)
```

**Engineering choices**

- **Data validation with pandera.** A strict schema checks every column's type and allowed values. It also checks a business rule: a customer billed for at least a month must have paid roughly one month's charges. The pipeline fails loudly on bad data instead of training on it.
- **No data leakage.** All feature engineering runs inside the scikit-learn `Pipeline`, so it is fitted on the training folds only. The test set is split off before any exploration.
- **Engineered features based on the EDA:** number of services, average monthly spend, whether the price has gone up, new-customer flag, autopay flag, a month-to-month × fiber interaction, a "no security or tech support" flag, and log-transformed total charges.
- **Imbalance handled with class weights** (`class_weight="balanced"` and XGBoost's `scale_pos_weight`) instead of resampling.
- **Reproducible.** Fixed random seeds, the same CV folds for every model, and every run's parameters and metrics logged to MLflow.
- **The demo cannot crash on new categories.** The encoder uses `handle_unknown="ignore"`, so an unseen category from the app produces zeros instead of an error.

## Run it yourself

```bash
git clone https://github.com/perfectmakuwerere/ML-Lab.git
cd ML-Lab
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.data       # clean, validate, split  → data/processed/
python -m src.train      # compare models, log to MLflow → models/best_model.joblib
streamlit run app.py     # open the demo in your browser
```

To browse the experiment runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Project structure

```
├── app.py                 Streamlit demo: enter a customer, get a churn risk score
├── src/
│   ├── data.py            loading, cleaning, pandera validation, train/test split
│   ├── features.py        feature engineering + preprocessing pipeline
│   └── train.py           cross-validated model comparison + MLflow tracking
├── notebooks/02_eda.ipynb exploratory data analysis
├── data/                  raw CSV + processed parquet splits
├── models/                saved best pipeline
├── reports/               cross-validation results
└── tests/
```

## Next steps

- Final evaluation on the held-out test set, with a confusion matrix at a chosen decision threshold
- Probability calibration, so a score of 40% means about a 40% chance of churning
- A threshold chosen from retention-campaign cost against the revenue it saves
- A FastAPI prediction endpoint and unit tests for the data and feature code

## Data

[IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) has 7,043 customers and 21 columns. It is a fictional sample dataset. Its 26.5% churn rate is much higher than at real carriers, which typically lose about 1% of postpaid customers a month.

---

**Perfect-Princess Makuwerere**: open to data science and machine learning roles.
