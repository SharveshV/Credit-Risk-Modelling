# Credit Risk Modeling: Loan Default Prediction

A classification project that estimates whether a loan applicant is likely to default, using customer, loan and credit bureau data. Built as a learning project based on Codebasics course material.

## Problem

Lenders need to rank applicants by risk before approving a loan. Only 8.6% of loans here defaulted, so the focus is on catching defaulters (recall) and ranking risk (AUC, Gini, KS) rather than accuracy.

## Data

Three tables joined on `cust_id` (50,000 rows, 33 columns):

| File | Contents |
|---|---|
| `customers.csv` | Age, income, employment, residence, location |
| `loans.csv` | Purpose, type, amounts, tenure, default flag |
| `bureau_data.csv` | Accounts, delinquencies, days past due, utilisation |

## Approach

1. Stratified 75/25 train-test split before EDA
2. Cleaning: mode imputation from train, category typo fix, business-rule filtering
3. Feature engineering: loan-to-income, delinquency ratio, average DPD per delinquency
4. Feature selection: VIF for multicollinearity, Information Value (> 0.02)
5. Models: Logistic Regression, Random Forest, XGBoost
6. Imbalance handling: undersampling and SMOTE-Tomek
7. Tuning: RandomizedSearchCV and Optuna

## Results (test set, default class)

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **Logistic Regression + SMOTE-Tomek + Optuna (selected)** | 0.56 | 0.94 | 0.70 |
| XGBoost + SMOTE-Tomek + Optuna | 0.74 | 0.84 | 0.79 |

Selected model: **AUC 0.984, Gini 0.967, KS 85.8**. The top two risk deciles contain 98.4% of test defaulters.

Logistic Regression was chosen for higher recall and easier interpretation, accepting lower precision. The main risk drivers are loan-to-income, credit utilisation and delinquency ratio.

## Limitations

- Predicted probabilities are not calibrated (training data was resampled), so treat them as risk scores rather than true default probabilities.
- Models were compared on the test set, and cross-validation was run after resampling, so CV scores are optimistic.
- The timing of some features (for example `principal_outstanding`) needs checking for leakage.
- No out-of-time validation.

## Project structure

```
.
├── credit_risk_model.ipynb
├── Datasets/              # customers.csv, loans.csv, bureau_data.csv
├── artifacts/             # model_data.joblib (create this folder before running)
├── requirements.txt
└── README.md
```

## How to run

Developed with Python 3.14.3.

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv env
source env/bin/activate      # Windows: env\Scripts\activate
pip install -r requirements.txt
mkdir -p artifacts
jupyter notebook credit_risk_model.ipynb
```

On macOS, XGBoost may also need `brew install libomp`.

## Next steps

- Move preprocessing and resampling into one pipeline
- Calibrate probabilities and tune the decision threshold
- Build a Streamlit app for scoring applicants
