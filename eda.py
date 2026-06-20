# ============================================
# EDA - EXPLORATORY DATA ANALYSIS
# Understanding the Loan Default Dataset
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("Reading CSV file...")
df = pd.read_csv("credit_risk.csv")

print(f"\nTotal rows: {len(df)}")
print(f"Total columns: {len(df.columns)}")

# ============================================
# BASIC INFO
# ============================================
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- First 5 rows ---")
print(df.head())

# ============================================
# CHECK FOR MISSING VALUES
# ============================================
print("\n--- Missing Values ---")
print(df.isnull().sum())

# ============================================
# TARGET VARIABLE DISTRIBUTION
# Number of people who default vs those who do not
# ============================================
print("\n--- Loan Status Distribution ---")
print(df['loan_status'].value_counts())
print(f"\nDefault Rate: {df['loan_status'].mean()*100:.2f}%")

# Create graph - target distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='loan_status', data=df, palette=['#378ADD', '#E04F5F'])
plt.title('Loan Status Distribution (0=No Default, 1=Default)', fontweight='bold')
plt.xlabel('Loan Status')
plt.ylabel('Count')
plt.savefig('eda_target_distribution.png', dpi=150)
print("\nGraph saved: eda_target_distribution.png")
plt.close()

# ============================================
# SUMMARY OF NUMERICAL COLUMNS
# ============================================
print("\n--- Numerical Summary ---")
print(df.describe())

# ============================================
# AGE DISTRIBUTION
# ============================================
plt.figure(figsize=(10, 6))
sns.histplot(df['person_age'], bins=30, kde=True, color='#378ADD')
plt.title('Age Distribution', fontweight='bold')
plt.xlabel('Age')
plt.savefig('eda_age_distribution.png', dpi=150)
print("Graph saved: eda_age_distribution.png")
plt.close()

# ============================================
# INCOME VS DEFAULT
# ============================================
plt.figure(figsize=(10, 6))
sns.boxplot(x='loan_status', y='person_income', data=df, palette=['#378ADD', '#E04F5F'])
plt.title('Income vs Loan Default', fontweight='bold')

# Limit applied because of outliers
plt.ylim(0, 200000)

plt.savefig('eda_income_vs_default.png', dpi=150)
print("Graph saved: eda_income_vs_default.png")
plt.close()

# ============================================
# LOAN GRADE VS DEFAULT RATE
# ============================================
plt.figure(figsize=(10, 6))
grade_default = df.groupby('loan_grade')['loan_status'].mean().sort_index()
sns.barplot(x=grade_default.index, y=grade_default.values, palette='Reds')
plt.title('Default Rate by Loan Grade', fontweight='bold')
plt.xlabel('Loan Grade')
plt.ylabel('Default Rate')
plt.savefig('eda_grade_vs_default.png', dpi=150)
print("Graph saved: eda_grade_vs_default.png")
plt.close()

print("\n" + "="*50)
print("EDA COMPLETE! 4 graphs have been generated!")
print("="*50)