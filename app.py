# Loan Default Risk Predictor
# Run: streamlit run app.py
import pickle
from pathlib import Path

import pandas as pd
import shap
import streamlit as st

MODEL_FILE = Path(__file__).parent / "best_model.pkl"

FACTORS = {
    "person_income": "Annual income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Employment length",
    "loan_intent": "Loan purpose",
    "loan_grade": "Loan grade",
    "loan_amnt": "Loan amount",
    "loan_int_rate": "Interest rate",
    "loan_percent_income": "Loan size vs income",
    "cb_person_default_on_file": "Previous default",
    "cb_person_cred_hist_length": "Credit history",
}

# Value used by the model -> text shown in the app
HOME = {"RENT": "Rent", "OWN": "Own", "MORTGAGE": "Mortgage", "OTHER": "Other"}
PURPOSE = {
    "PERSONAL": "Personal", "EDUCATION": "Education", "MEDICAL": "Medical",
    "VENTURE": "Business venture", "HOMEIMPROVEMENT": "Home improvement",
    "DEBTCONSOLIDATION": "Debt consolidation",
}
YES_NO = {"N": "No", "Y": "Yes"}

LOWER_RISK_EXAMPLE = {
    "income": 50000, "emp_length": 5, "home": "RENT", "past_default": "N",
    "history": 5, "amount": 10000, "purpose": "PERSONAL", "grade": "B", "rate": 11.0,
}
HIGH_RISK_EXAMPLE = {
    **LOWER_RISK_EXAMPLE, "amount": 35000, "grade": "F", "rate": 18.0,
}

RED, GREEN = "#B3261E", "#1B7F4B"

st.set_page_config(
    page_title="Loan Default Risk Predictor",
    page_icon=":material/account_balance:",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { max-width: 1120px; padding-top: 3.5rem; }
    .risk { font-size: 3.5rem; font-weight: 700; line-height: 1.1; }
    .verdict { font-size: 1.1rem; font-weight: 600; margin-bottom: 1.25rem; }
    .scale { position: relative; height: 12px; border-radius: 6px; background: #E4E9F0; }
    .scale .fill { height: 100%; border-radius: 6px; }
    .scale .cut { position: absolute; top: -5px; width: 2px; height: 22px; background: #16202E; }
    .cut-label { position: relative; height: 1.6rem; font-size: .85rem; margin-top: 8px; }
    .cut-label span { position: absolute; white-space: nowrap; }
    .reason { display: grid; grid-template-columns: 10rem 1fr 4.5rem;
              gap: 12px; align-items: center; margin: 10px 0; font-size: .95rem; }
    .reason .track { height: 10px; border-radius: 5px; background: #E4E9F0; }
    .reason .bar { height: 100%; border-radius: 5px; }
    .reason .word { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# MODEL

@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        saved = pickle.load(f)
    return saved, shap.TreeExplainer(saved["model"]["model"])


saved, explainer = load_model()
threshold = saved["threshold"]


def explain(applicant):
    """How much each factor moved the risk up (+) or down (-), biggest first."""
    prepare = saved["model"]["prepare"]
    values = explainer.shap_values(prepare.transform(applicant))[0]
    names = [name.split("__")[1] for name in prepare.get_feature_names_out()]
    effects = pd.Series(values, index=names)
    return effects.reindex(effects.abs().sort_values(ascending=False).index)


# HELPERS

def use_example(example):
    st.session_state.update(example)


def show_risk(probability):
    high = probability >= threshold
    colour = RED if high else GREEN
    verdict = "High risk: review carefully" if high else "Lower risk: below the cut-off"
    st.markdown(
        f'<div class="risk" style="color:{colour}">{probability:.1%}</div>'
        f'<div class="verdict" style="color:{colour}">{verdict}</div>'
        f'<div class="scale">'
        f'<div class="fill" style="width:{probability:.1%};background:{colour}"></div>'
        f'<div class="cut" style="left:{threshold:.0%}"></div></div>'
        f'<div class="cut-label"><span style="left:{threshold:.0%}">'
        f'Cut-off {threshold:.0%}</span></div>',
        unsafe_allow_html=True,
    )


def show_reasons(effects):
    biggest = effects.abs().max()
    rows = ""
    for name, effect in effects.items():
        colour, word = (RED, "Raises") if effect > 0 else (GREEN, "Lowers")
        width = abs(effect) / biggest if biggest else 0
        rows += (
            f'<div class="reason"><div>{FACTORS[name]}</div>'
            f'<div class="track"><div class="bar" '
            f'style="width:{width:.0%};background:{colour}"></div></div>'
            f'<div class="word" style="color:{colour}">{word}</div></div>'
        )
    st.markdown(rows, unsafe_allow_html=True)


# PAGE

for key, value in LOWER_RISK_EXAMPLE.items():
    st.session_state.setdefault(key, value)

st.title("Loan Default Risk Predictor")
st.markdown("Change any detail and the risk updates straight away.")

form, result = st.columns([1, 1], gap="large")

with form:
    left, right = st.columns(2)
    left.button("Lower-risk example", on_click=use_example,
                args=(LOWER_RISK_EXAMPLE,), width="stretch")
    right.button("High-risk example", on_click=use_example,
                 args=(HIGH_RISK_EXAMPLE,), width="stretch")

    st.subheader("Applicant")
    left, right = st.columns(2)
    income = left.number_input("Annual income ($)", min_value=1, step=1000, key="income")
    emp_length = right.number_input("Years employed", 0, 50, key="emp_length")
    home = left.selectbox("Home ownership", list(HOME), format_func=HOME.get, key="home")
    history = right.number_input("Years of credit history", 0, 50, key="history")
    past_default = st.radio("Defaulted before?", list(YES_NO), format_func=YES_NO.get,
                            horizontal=True, key="past_default")

    st.subheader("Loan")
    left, right = st.columns(2)
    amount = left.number_input("Loan amount ($)", min_value=1, step=500, key="amount")
    purpose = right.selectbox("Purpose", list(PURPOSE), format_func=PURPOSE.get, key="purpose")
    grade = left.selectbox("Loan grade", list("ABCDEFG"), key="grade",
                           help="Set by the lender. A is the safest, G is the riskiest.")
    rate = right.number_input("Interest rate (%)", 0.0, 30.0, step=0.5, key="rate")

    low, high = saved["grade_rates"][grade]
    if not low <= rate <= high:
        st.warning(
            f"Grade {grade} loans in the training data had rates from {low:.1f}% "
            f"to {high:.1f}%. The result may be less reliable."
        )

applicant = pd.DataFrame([{
    "person_income": income,
    "person_home_ownership": home,
    "person_emp_length": emp_length,
    "loan_intent": purpose,
    "loan_grade": grade,
    "loan_amnt": amount,
    "loan_int_rate": rate,
    "loan_percent_income": round(amount / income, 2),
    "cb_person_default_on_file": past_default,
    "cb_person_cred_hist_length": history,
}])
probability = float(saved["model"].predict_proba(applicant)[0, 1])

with result:
    with st.container(border=True):
        st.subheader("Chance of default")
        show_risk(probability)
        st.subheader("Main reasons")
        show_reasons(explain(applicant).head(5))
        st.caption(
            "Longer bars had a bigger effect, compared with an average loan in the "
            "training data. These are patterns the model learned, not proven causes."
        )

st.divider()
st.caption(
    "For learning only, not for real lending decisions. "
    "Built by Palak Rajput · [View code](https://github.com/PalakRajput-AI/loandefault)"
)