# Loan Default Risk Predictor

A machine learning web app that estimates the chance that a loan applicant will default.

**Live demo:** https://loandefault-mmssqoxvlhd4nkgzersiew.streamlit.app/

## Problem

A lender has to judge the risk of a loan before approving it. Missing a likely defaulter usually costs more than reviewing a good applicant twice, so this project tunes the decision cut-off around that difference.

## Results (test set, 20% of the data)

| Metric | Value |
|---|---|
| Recall (defaulters caught) | 84.4% |
| Precision (correct "high risk" flags) | 65.3% |
| ROC-AUC | 0.942 |
| Decision threshold | 0.14 |

## Approach

- **Data:** 32,581 loan records, about 22% of them defaults
- **Cleaning:** removed ages above 100 and employment lengths above 50 years
- **Split:** 60% train, 20% validation, 20% test (stratified)
- **Pipeline:** ordinal encoding and `HistGradientBoostingClassifier`, which handles missing values itself
- **Threshold:** chosen on the validation set, assuming a missed defaulter costs 5 times as much as a false alarm

## Limitations

- About 1 in 3 "high risk" flags is a false alarm, so a flag should lead to a review, not an automatic rejection.
- Loan grade and interest rate are usually set by a lender's own risk assessment, so the model suits a stage after those are known.
- The model uses age. It has not been checked for fairness and should not be used for real lending decisions.
- The 5:1 cost ratio is an assumption, not a figure from a real lender.

## Project files

| File | Purpose |
|---|---|
| `train.py` | Trains the model and saves `best_model.pkl` |
| `app.py` | Streamlit web app |
| `eda.py` | Exploratory data analysis and charts |
| `credit_risk.csv` | Dataset |

## Run locally

Needs Python 3.13.

```
git clone https://github.com/PalakRajput-AI/loandefault.git
cd loandefault
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Next steps

- Show the reason behind each prediction with SHAP
- Add cross-validation and hyperparameter tuning
- Check how results differ across age groups

