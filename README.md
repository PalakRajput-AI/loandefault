#  Loan Default Risk Predictor

> Machine learning system that predicts the likelihood of a loan applicant defaulting, using EDA, feature engineering, and a Random Forest classifier — deployed as an interactive web app.

 **Live Demo:** [https://loandefault-mmssqoxvlhd4nkgzersiew.streamlit.app/](https://loandefault-mmssqoxvlhd4nkgzersiew.streamlit.app/)

---

##  Problem Statement

Lenders need to assess the risk of default before approving a loan. Manual underwriting is slow and inconsistent. This project builds a classification model that predicts default risk from applicant attributes (income, employment history, loan grade, credit history) and serves predictions through a live web interface.

---

##  What This Project Demonstrates

- Exploratory Data Analysis — distribution analysis, outlier detection, default-rate breakdowns by loan grade
- Feature engineering — categorical encoding, missing value imputation, feature scaling
- Model comparison — Logistic Regression (baseline) vs Random Forest, evaluated on accuracy, precision, recall, F1, and ROC-AUC
- Model interpretability — feature importance ranking to explain what drives default risk
- End-to-end deployment — from raw CSV to a live, interactive prediction tool

---

##  Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| Data Processing | pandas, NumPy |
| Modeling | scikit-learn (Logistic Regression, Random Forest) |
| Visualization | Matplotlib, Seaborn |
| Deployment | Streamlit Community Cloud |

---

## Model Performance

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 84.6% | 92.1% |
| Precision | 74.0% | 96.7% |
| Recall | 45.0% | 66.1% |
| ROC-AUC | 84.2% | 91.4% |

Random Forest was selected as the final model based on its superior performance across all metrics.

---

##  Project Structure

loandefault/
├── credit_risk.csv
├── eda.py
├── preprocessing.py
├── train_model.py
├── app.py
├── best_model.pkl
├── requirements.txt
└── README.md

---

##  Key Insights

- Loan grade and interest rate were among the strongest predictors of default
- Applicants with a prior default on file showed significantly higher default probability
- Random Forest's higher precision means very few false default-flags, making it suitable for risk-sensitive lending decisions

---

##  How to Run Locally

git clone https://github.com/PalakRajput-AI/loandefault.git
cd loandefault
pip install -r requirements.txt
python eda.py
python preprocessing.py
python train_model.py
streamlit run app.py


