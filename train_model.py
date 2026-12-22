# Trains the loan default model and saves it to best_model.pkl
# Run: python train.py
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

# Assumption: missing a defaulter is 5 times worse than a false alarm
COST_MISSED = 5
COST_FALSE_ALARM = 1

# 1. Load and remove impossible values (empty values are kept)
df = pd.read_csv("credit_risk.csv")
df = df[(df["person_age"] <= 100) & ~(df["person_emp_length"] > 50)]

X = df.drop(columns="loan_status")
y = df["loan_status"]

# 2. Split: 60% train, 20% validation, 20% test
X_train, X_rest, y_train, y_rest = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(
    X_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest)

# 3. One pipeline: text to numbers, then the model
text_cols = ["person_home_ownership", "loan_intent",
             "loan_grade", "cb_person_default_on_file"]
prepare = ColumnTransformer(
    [("text", OrdinalEncoder(), text_cols)], remainder="passthrough")
model = Pipeline([
    ("prepare", prepare),
    ("model", HistGradientBoostingClassifier(random_state=42)),  # handles empty values
])
model.fit(X_train, y_train)

# 4. Choose the cut-off on the validation set
val_prob = model.predict_proba(X_val)[:, 1]

def total_cost(threshold):
    tn, fp, fn, tp = confusion_matrix(y_val, val_prob >= threshold).ravel()
    return fn * COST_MISSED + fp * COST_FALSE_ALARM

threshold = float(min(np.arange(0.05, 0.95, 0.01), key=total_cost))

# 5. Final check on the test set
test_prob = model.predict_proba(X_test)[:, 1]
test_pred = test_prob >= threshold
print(f"Threshold: {threshold:.2f}")
print(f"Recall:    {recall_score(y_test, test_pred):.3f}")
print(f"Precision: {precision_score(y_test, test_pred):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, test_prob):.3f}")

# 6. Save
with open("best_model.pkl", "wb") as f:
    pickle.dump({"model": model, "threshold": threshold}, f)
print("Saved best_model.pkl")
