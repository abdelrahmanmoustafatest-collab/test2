import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Loan Credit Risk Predictor", page_icon="💳", layout="wide")
BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE_DIR / "model.h5")
    scaler = joblib.load(BASE_DIR / "scaler.h5")
    return model, scaler

st.title("Loan Credit Risk Classification")
st.caption("Predict whether a loan applicant is likely to fully repay their loan, using your trained Random Forest model.")

try:
    model, scaler = load_artifacts()
except Exception as e:
    st.error("Could not load model.h5 and scaler.h5. Put both files beside app.py (see README).")
    st.exception(e)
    st.stop()

PURPOSES = ["all_other", "credit_card", "debt_consolidation", "educational", "home_improvement", "major_purchase", "small_business"]

with st.form("applicant_form"):
    st.subheader("Applicant information")
    a, b, c = st.columns(3)
    with a:
        credit_policy = st.selectbox("Credit policy", [1, 0], format_func=lambda x: "Meets credit policy" if x == 1 else "Does not meet credit policy")
        purpose = st.selectbox("Loan purpose", PURPOSES)
        int_rate = st.number_input("Interest rate (decimal)", min_value=0.0, max_value=1.0, value=0.12, step=0.005, help="For example, 0.12 means 12%.")
        installment = st.number_input("Monthly installment ($)", min_value=0.0, value=250.0, step=10.0)
    with b:
        annual_income = st.number_input("Annual income ($)", min_value=1.0, value=60000.0, step=1000.0)
        dti = st.number_input("Debt-to-income ratio (DTI)", min_value=0.0, value=15.0, step=0.5)
        fico = st.slider("FICO credit score", 300, 850, 700)
        credit_line_days = st.number_input("Days with credit line", min_value=0.0, value=4000.0, step=100.0)
    with c:
        revolving_balance = st.number_input("Revolving balance ($)", min_value=0.0, value=10000.0, step=500.0)
        revolving_util = st.number_input("Revolving utilization (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
        inquiries = st.number_input("Inquiries in last 6 months", min_value=0, value=1, step=1)
        delinquencies = st.number_input("Delinquencies in last 2 years", min_value=0, value=0, step=1)
        public_records = st.number_input("Public records", min_value=0, value=0, step=1)

    submitted = st.form_submit_button("Predict credit risk", type="primary", use_container_width=True)

if submitted:
    # Match the exact feature columns and order used during notebook training.
    row = {
        "credit.policy": credit_policy,
        "int.rate": int_rate,
        "installment": installment,
        "log.annual.inc": __import__('math').log(annual_income),
        "dti": dti,
        "fico": fico,
        "days.with.cr.line": credit_line_days,
        "revol.bal": revolving_balance,
        "revol.util": revolving_util,
        "inq.last.6mths": inquiries,
        "delinq.2yrs": delinquencies,
        "pub.rec": public_records,
        "purpose_credit_card": int(purpose == "credit_card"),
        "purpose_debt_consolidation": int(purpose == "debt_consolidation"),
        "purpose_educational": int(purpose == "educational"),
        "purpose_home_improvement": int(purpose == "home_improvement"),
        "purpose_major_purchase": int(purpose == "major_purchase"),
        "purpose_small_business": int(purpose == "small_business"),
    }
    feature_order = [
        "credit.policy", "int.rate", "installment", "log.annual.inc", "dti", "fico",
        "days.with.cr.line", "revol.bal", "revol.util", "inq.last.6mths",
        "delinq.2yrs", "pub.rec", "purpose_credit_card", "purpose_debt_consolidation",
        "purpose_educational", "purpose_home_improvement", "purpose_major_purchase",
        "purpose_small_business"
    ]
    input_df = pd.DataFrame([row], columns=feature_order)
    scaled_input = scaler.transform(input_df)
    prediction = int(model.predict(scaled_input)[0])

    st.divider()
    st.subheader("Prediction")
    if prediction == 1:
        st.warning("**Risk indication: Loan may not be fully paid.**")
        st.write("The model classified this applicant as `not.fully.paid = 1`.")
    else:
        st.success("**Risk indication: Loan is predicted to be fully paid.**")
        st.write("The model classified this applicant as `not.fully.paid = 0`.")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(scaled_input)[0]
        classes = list(model.classes_)
        probability_not_paid = float(probs[classes.index(1)]) if 1 in classes else 0.0
        probability_paid = float(probs[classes.index(0)]) if 0 in classes else 0.0
        x, y = st.columns(2)
        x.metric("Predicted probability: fully paid", f"{probability_paid:.1%}")
        y.metric("Predicted probability: not fully paid", f"{probability_not_paid:.1%}")
        st.progress(probability_not_paid, text="Model probability of not fully paid")

    with st.expander("Review submitted input values"):
        st.dataframe(input_df, use_container_width=True)

st.divider()
st.caption("Educational demo only. This model prediction is not a financial decision or a substitute for professional credit assessment.")
