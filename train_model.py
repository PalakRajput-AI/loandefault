# ============================================
# MACHINE LEARNING MODEL TRAINING
# Logistic Regression vs Random Forest
# ============================================

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    classification_report, roc_curve
)

# ============================================
# LOAD PROCESSED DATA
# ============================================
print("Loading processed data...")

with open('processed_data.pkl', 'rb') as f:
    data = pickle.load(f)

X_train = data['X_train']
X_test = data['X_test']
y_train = data['y_train']
y_test = data['y_test']
feature_names = data['feature_names']

print(f"Training rows: {X_train.shape[0]}")
print(f"Testing rows: {X_test.shape[0]}")

# ============================================
# MODEL 1: LOGISTIC REGRESSION
# ============================================
print("\n" + "=" * 50)
print("MODEL 1: Logistic Regression")
print("=" * 50)

log_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

log_model.fit(X_train, y_train)

log_pred = log_model.predict(X_test)
log_proba = log_model.predict_proba(X_test)[:, 1]

print(f"\nAccuracy: {accuracy_score(y_test, log_pred):.4f}")
print(f"Precision: {precision_score(y_test, log_pred):.4f}")
print(f"Recall: {recall_score(y_test, log_pred):.4f}")
print(f"F1-Score: {f1_score(y_test, log_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, log_proba):.4f}")

# ============================================
# MODEL 2: RANDOM FOREST
# ============================================
print("\n" + "=" * 50)
print("MODEL 2: Random Forest")
print("=" * 50)

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_proba = rf_model.predict_proba(X_test)[:, 1]

print(f"\nAccuracy: {accuracy_score(y_test, rf_pred):.4f}")
print(f"Precision: {precision_score(y_test, rf_pred):.4f}")
print(f"Recall: {recall_score(y_test, rf_pred):.4f}")
print(f"F1-Score: {f1_score(y_test, rf_pred):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_test, rf_proba):.4f}")

# ============================================
# CONFUSION MATRIX - RANDOM FOREST
# (Selected as the better-performing model)
# ============================================
plt.figure(figsize=(8, 6))

cm = confusion_matrix(y_test, rf_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['No Default', 'Default'],
    yticklabels=['No Default', 'Default']
)

plt.title('Confusion Matrix - Random Forest', fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')

plt.savefig('model_confusion_matrix.png', dpi=150)

print("\nGraph saved: model_confusion_matrix.png")
plt.close()

# ============================================
# ROC CURVE COMPARISON
# ============================================
plt.figure(figsize=(8, 6))

fpr_log, tpr_log, _ = roc_curve(y_test, log_proba)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_proba)

plt.plot(
    fpr_log,
    tpr_log,
    label=f'Logistic Regression (AUC={roc_auc_score(y_test, log_proba):.3f})',
    color='#378ADD'
)

plt.plot(
    fpr_rf,
    tpr_rf,
    label=f'Random Forest (AUC={roc_auc_score(y_test, rf_proba):.3f})',
    color='#E04F5F'
)

plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison', fontweight='bold')
plt.legend()

plt.savefig('model_roc_curve.png', dpi=150)

print("Graph saved: model_roc_curve.png")
plt.close()

# ============================================
# FEATURE IMPORTANCE - RANDOM FOREST
# ============================================
plt.figure(figsize=(10, 8))

importance = pd.Series(
    rf_model.feature_importances_,
    index=feature_names
).sort_values(ascending=False)

sns.barplot(
    x=importance.values[:10],
    y=importance.index[:10],
    palette='viridis'
)

plt.title('Top 10 Important Features (Random Forest)', fontweight='bold')
plt.xlabel('Importance Score')

plt.savefig('model_feature_importance.png', dpi=150)

print("Graph saved: model_feature_importance.png")
plt.close()

# ============================================
# SAVE THE BEST MODEL
# ============================================
with open('best_model.pkl', 'wb') as f:
    pickle.dump({
        'model': rf_model,
        'scaler': data['scaler'],
        'feature_names': feature_names
    }, f)

print("\n" + "=" * 50)
print("Best model (Random Forest) saved: best_model.pkl")
print("MODEL TRAINING COMPLETE!")
print("=" * 50)
