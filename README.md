# Loan Default Risk Predictor

Estimates the chance that a loan applicant will default, and shows the main reasons behind each result.

**🚀 Live demo:** https://loandefault-mmssqoxvlhd4nkgzersiew.streamlit.app/

![Loan app showing a high-risk result and its main reasons](loan.png)

## Problem

Missing a likely defaulter usually costs a lender more than reviewing a good applicant twice. This project chooses its model and its risk cut-off around that difference.

## Results

Tested on 6,482 loans that were not used for training or for choosing the cut-off.

| Model | ROC-AUC | Recall | Precision | Cost |
|---|---|---|---|---|
| Logistic Regression | 0.869 | 76.7% | 56.4% | 2,492 |
| Random Forest | 0.931 | 85.0% | 60.8% | 1,840 |
| **Gradient Boosting** | **0.941** | **83.7%** | **71.6%** | **1,625** |

- **Cost** counts 5 for each missed defaulter and 1 for each false alarm, so lower is better.
- **Cut-off:** 18% instead of the usual 50%, which lowers the cost of the final model by 16% (from 1,940 to 1,625).
- **5-fold cross-validation:** ROC-AUC of 0.944 (± 0.004).

## Approach

1. **Clean:** remove 165 repeated rows, ages above 100 and employment lengths above 50 years, which leaves 32,409 loans (22% defaulted).
2. **Split:** 60% training, 20% validation, 20% test, with the same share of defaults in each.
3. **Compare:** train three models and choose the best model and cut-off on the validation data only.
4. **Explain:** use SHAP to show which details raised or lowered the risk of each applicant.

**Why age is not used:** a loan decision should not depend on age. Leaving it out changed ROC-AUC only from 0.942 to 0.941.

## App Features

- The risk updates as soon as a detail changes
- Main reasons behind each result
- A warning when the interest rate is unusual for the loan grade
- One-click lower-risk and high-risk examples

## Tech Stack

Python, pandas, scikit-learn, SHAP, Streamlit, Matplotlib, Seaborn

## Run Locally

```
git clone https://github.com/PalakRajput-AI/loandefault.git
cd loandefault
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On Mac or Linux, use `source venv/bin/activate` instead. To train the model again, run `python train.py`.

## Project Structure

| File | Purpose |
|---|---|
| `train.py` | Compares the models and saves the best one |
| `app.py` | Streamlit app |
| `eda.py` | Data exploration and charts |
| `credit_risk.csv` | Dataset |
| `best_model.pkl` | Saved model and cut-off |

## Limitations

- About 3 in 10 high-risk flags are false alarms, so a flag should lead to a review, not a rejection.
- Loan grade and interest rate come from the lender's own checks, so the model only works after those are known.
- The 5 to 1 cost is an assumption, not a figure from a real lender.
- Leaving out age does not prove that the model is fair to every group.
- This is a learning project and should not be used for real lending decisions.

## Author

**Palak Rajput** · [GitHub](https://github.com/PalakRajput-AI) · [LinkedIn](https://www.linkedin.com/in/palak-rajput-ai-pal2005)