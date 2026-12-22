# Loan Default Risk Predictor
# Run: streamlit run app.py
import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Default Predictor", page_icon="💰")

@st.cache_resource
def load_model():
    with open("best_model.pkl", "rb") as f:
        return pickle.load(f)

saved = load_model()
model, threshold = saved["model"], saved["threshold"]

st.title("💰 Loan Default Risk Predictor")
st.write("Enter applicant details to predict the risk of loan default.")

col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", 18, 100, 30)
    income = st.number_input("Annual Income ($)", min_value=1, value=50000)
    home = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
    emp_length = st.number_input("Employment Length (Years)", 0, 50, 5)
    intent = st.selectbox("Loan Purpose", ["PERSONAL", "EDUCATION", "MEDICAL",
                          "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
with col2:
    grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
    amount = st.number_input("Loan Amount ($)", min_value=1, value=10000)
    rate = st.number_input("Interest Rate (%)", 0.0, 30.0, 10.0)
    past_default = st.selectbox("Previous Default on File", ["N", "Y"])
    history = st.number_input("Credit History Length (Years)", 0, 50, 5)

if st.button("Predict Default Risk", type="primary"):
    applicant = pd.DataFrame([{
        "person_age": age,
        "person_income": income,
        "person_home_ownership": home,
        "person_emp_length": emp_length,
        "loan_intent": intent,
        "loan_grade": grade,
        "loan_amnt": amount,
        "loan_int_rate": rate,
        "loan_percent_income": round(amount / income, 2),
        "cb_person_default_on_file": past_default,
        "cb_person_cred_hist_length": history,
    }])
    probability = float(model.predict_proba(applicant)[0, 1])

    if probability >= threshold:
        st.error("HIGH RISK: review this application carefully.")
    else:
        st.success("LOWER RISK: below the risk cut-off.")
    st.metric("Default Probability", f"{probability:.1%}")
    st.caption(f"Applications at {threshold:.0%} or higher are marked high risk.")
    st.progress(probability)
