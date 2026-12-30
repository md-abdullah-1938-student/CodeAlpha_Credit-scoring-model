# Credit Scoring Model (CodeAlpha ML Internship, Task 1)

Predicts whether a loan applicant is a bad credit risk.

## Data
German Credit dataset: 1000 applicants, 300 of them bad risk.
Source: https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv
It has no direct income or total-debt columns; loan amount, duration, installment rate,
savings, employment and credit history stand in for them.

## Method
- Engineered features: monthly_payment, amount_per_age, log_amount
- Removed sex/marital status and foreign-worker columns for fairness
- Logistic Regression, Decision Tree and Random Forest, with balanced class weights
- 80/20 stratified split; model chosen by 5-fold cross-validation on the training data

## Results (positive class = bad risk)
| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.758 | 0.765 | 0.576 | 0.817 | 0.676 | 0.815 |
| Decision Tree | 0.696 | 0.640 | 0.436 | 0.683 | 0.532 | 0.682 |
| Random Forest | 0.796 | 0.720 | 0.524 | 0.733 | 0.611 | 0.804 |

Random Forest was selected for its cross-validation score. Logistic Regression did
slightly better on the 200-row test set, so the two are close.

## Run
    pip install -r requirements.txt
    python credit_scoring.py
