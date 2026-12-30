"""CodeAlpha Task 1: Credit Scoring Model (German Credit dataset)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent

# 1. Load data. Target: 1 = bad credit risk (the case we want to catch)
df = pd.read_csv(HERE / "GermanCredit.csv")
y = (df.pop("credit_risk") == 0).astype(int)
# Drop sensitive attributes so the model cannot score people on them
X = df.drop(columns=["personal_status_sex", "foreign_worker"])

# 2. Feature engineering
X["monthly_payment"] = X["amount"] / X["duration"]
X["amount_per_age"] = X["amount"] / X["age"]
X["log_amount"] = np.log(X["amount"])

cat = X.select_dtypes(exclude="number").columns.tolist()
num = X.select_dtypes(include="number").columns.tolist()
prep = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])

# 3. Split, then compare models using cross-validation on the training set only
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=10,
                                            class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                            class_weight="balanced", random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    rows.append({"Model": name, "CV ROC-AUC": cv_auc,
                 "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "Test ROC-AUC": roc_auc_score(y_test, prob)})
    fitted[name] = pipe

results = pd.DataFrame(rows).set_index("Model").round(3)
print(results.to_string())
results.to_csv(HERE / "results.csv")

best = results["CV ROC-AUC"].idxmax()
print(f"\nBest model (by cross-validation): {best}")

# 4. Plots
fig, ax = plt.subplots()
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--")
fig.savefig(HERE / "roc_curves.png", dpi=150, bbox_inches="tight")

disp = ConfusionMatrixDisplay.from_estimator(
    fitted[best], X_test, y_test, display_labels=["Good", "Bad"])
disp.ax_.set_title(best)
disp.figure_.savefig(HERE / "confusion_matrix.png", dpi=150, bbox_inches="tight")
