# ============================================
# DATA PREPROCESSING + FEATURE ENGINEERING
# ============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("Reading CSV file...")
df = pd.read_csv("credit_risk.csv")

print(f"Total rows (before cleaning): {len(df)}")

# ============================================
# STEP 1: HANDLE MISSING VALUES
# ============================================
print("\n--- Missing Values Before ---")
print(df.isnull().sum())

# Fill missing values in numerical columns using median
df['person_emp_length'] = df['person_emp_length'].fillna(df['person_emp_length'].median())
df['loan_int_rate'] = df['loan_int_rate'].fillna(df['loan_int_rate'].median())

print("\n--- Missing Values After ---")
print(df.isnull().sum())

# ============================================
# STEP 2: REMOVE OUTLIERS
# (Unrealistic values such as age > 100)
# ============================================
df = df[df['person_age'] <= 100]
df = df[df['person_emp_length'] <= 50]

print(f"\nTotal rows (after cleaning outliers): {len(df)}")

# ============================================
# STEP 3: ENCODE CATEGORICAL COLUMNS
# (Convert text values into numerical values)
# ============================================
categorical_cols = [
    'person_home_ownership',
    'loan_intent',
    'loan_grade',
    'cb_person_default_on_file'
]

label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"\n{col} encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")

# ============================================
# STEP 4: SEPARATE FEATURES (X) AND TARGET (y)
# ============================================
X = df.drop('loan_status', axis=1)
y = df['loan_status']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ============================================
# STEP 5: TRAIN-TEST SPLIT (80% TRAIN, 20% TEST)
# ============================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTraining set: {X_train.shape[0]} rows")
print(f"Testing set: {X_test.shape[0]} rows")

# ============================================
# STEP 6: FEATURE SCALING
# (Bring all numerical values to a similar range)
# ============================================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nScaling complete!")

# ============================================
# SAVE PROCESSED DATA
# (Will be used in the next step)
# ============================================
import pickle

with open('processed_data.pkl', 'wb') as f:
    pickle.dump({
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': list(X.columns)
    }, f)

print("\nProcessed data saved: processed_data.pkl")
print("\nTEST SUCCESSFUL! Data preprocessing complete!")