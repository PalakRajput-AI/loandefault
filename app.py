# ============================================
# LOAN DEFAULT PREDICTOR - STREAMLIT APP
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Configure Streamlit page
st.set_page_config(
    page_title="Loan Default Predictor",
    page_icon="💰",
    layout="centered"
)

# ============================================
# LOAD TRAINED MODEL
# ============================================
with open('best_model.pkl', 'rb') as f:
    saved_data = pickle.load(f)

model = saved_data['model']
scaler = saved_data['scaler']
feature_names = saved_data['feature_names']

# ============================================
# APPLICATION HEADER
# ============================================
st.title("💰 Loan Default Risk Predictor")
st.markdown("Enter applicant details to predict the risk of loan default.")
st.markdown("---")

# ============================================
# USER INPUT SECTION
# ============================================
col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30
    )

    income = st.number_input(
        "Annual Income ($)",
        min_value=0,
        value=50000
    )

    home_ownership = st.selectbox(
        "Home Ownership",
        ["RENT", "OWN", "MORTGAGE", "OTHER"]
    )

    emp_length = st.number_input(
        "Employment Length (Years)",
        min_value=0,
        max_value=50,
        value=5
    )

    loan_intent = st.selectbox(
        "Loan Purpose",
        [
            "PERSONAL",
            "EDUCATION",
            "MEDICAL",
            "VENTURE",
            "HOMEIMPROVEMENT",
            "DEBTCONSOLIDATION"
        ]
    )

with col2:
    loan_grade = st.selectbox(
        "Loan Grade",
        ["A", "B", "C", "D", "E", "F", "G"]
    )

    loan_amount = st.number_input(
        "Loan Amount ($)",
        min_value=0,
        value=10000
    )

    interest_rate = st.number_input(
        "Interest Rate (%)",
        min_value=0.0,
        max_value=30.0,
        value=10.0
    )

    default_history = st.selectbox(
        "Previous Default on File",
        ["N", "Y"]
    )

    credit_hist_length = st.number_input(
        "Credit History Length (Years)",
        min_value=0,
        max_value=50,
        value=5
    )

# ============================================
# PREDICTION SECTION
# ============================================
if st.button("🔍 Predict Default Risk", type="primary"):

    # Calculate loan-to-income ratio
    loan_percent_income = (
        loan_amount / income if income > 0 else 0
    )

    # ========================================
    # LABEL ENCODING MAPPINGS
    # Must match training preprocessing
    # ========================================
    home_map = {
        "MORTGAGE": 0,
        "OTHER": 1,
        "OWN": 2,
        "RENT": 3
    }

    intent_map = {
        "DEBTCONSOLIDATION": 0,
        "EDUCATION": 1,
        "HOMEIMPROVEMENT": 2,
        "MEDICAL": 3,
        "PERSONAL": 4,
        "VENTURE": 5
    }

    grade_map = {
        "A": 0,
        "B": 1,
        "C": 2,
        "D": 3,
        "E": 4,
        "F": 5,
        "G": 6
    }

    default_map = {
        "N": 0,
        "Y": 1
    }

    # ========================================
    # CREATE INPUT DATAFRAME
    # ========================================
    input_data = pd.DataFrame([{
        'person_age': age,
        'person_income': income,
        'person_home_ownership': home_map[home_ownership],
        'person_emp_length': emp_length,
        'loan_intent': intent_map[loan_intent],
        'loan_grade': grade_map[loan_grade],
        'loan_amnt': loan_amount,
        'loan_int_rate': interest_rate,
        'loan_percent_income': loan_percent_income,
        'cb_person_default_on_file': default_map[default_history],
        'cb_person_cred_hist_length': credit_hist_length
    }])

    # Maintain same feature order as training
    input_data = input_data[feature_names]

    # ========================================
    # APPLY FEATURE SCALING
    # ========================================
    input_scaled = scaler.transform(input_data)

    # ========================================
    # MODEL PREDICTION
    # ========================================
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.markdown("---")

    if prediction == 1:
        st.error(
            "⚠️ HIGH RISK — This applicant is likely to default on the loan."
        )
        st.metric(
            "Default Probability",
            f"{probability * 100:.1f}%"
        )
    else:
        st.success(
            "✅ LOW RISK — This applicant is likely to repay the loan."
        )
        st.metric(
            "Default Probability",
            f"{probability * 100:.1f}%"
        )

    st.progress(float(probability))

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.caption(
    "Built with Python, Scikit-learn, and Streamlit | "
    "Model: Random Forest (92.1% Accuracy)"
)