import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_loan_model.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Loan Approval Prediction", page_icon="💰", layout="centered")

st.title("Loan Approval Prediction System")
st.write(
    "Enter the applicant's details below to predict whether the loan will be "
    "approved or rejected."
)

no_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=0, step=1)

education = st.selectbox("Education", ["Graduate", "Not Graduate"])

self_employed = st.selectbox("Self Employed", ["No", "Yes"])

income_annum = st.number_input("Annual Income", min_value=0, value=24000, step=1000)

loan_amount = st.number_input("Loan Amount", min_value=0, value=1000, step=100, placeholder="$$$")

loan_term = st.number_input("Loan Term (month)", min_value=1, max_value=50, value=10, step=1)

cibil_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700, step=1)

residential_assets_value = st.number_input("Residential Assets Value", min_value=0, value=0, step=10000)

commercial_assets_value = st.number_input("Commercial Assets Value", min_value=0, value=0, step=10000)

luxury_assets_value = st.number_input("Luxury Assets Value", min_value=0, value=0, step=10000)

bank_asset_value = st.number_input("Bank Asset Value", min_value=0, value=0, step=10000)


if st.button("Predict Loan Status"):
    
    input_data = {
        "no_of_dependents": no_of_dependents,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score,
        "residential_assets_value": residential_assets_value,
        "commercial_assets_value": commercial_assets_value,
        "luxury_assets_value": luxury_assets_value,
        "bank_asset_value": bank_asset_value,
        "education_Not Graduate": 1 if education == "Not Graduate" else 0,
        "self_employed_Yes": 1 if self_employed == "Yes" else 0
    }

    input_df = pd.DataFrame([input_data])

    
    for col in model_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    
    input_df = input_df[model_columns]

    
    prediction = model.predict(input_df)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(input_df)[0]
        rejection_prob = probability[0]
        approval_prob = probability[1]
    else:
        rejection_prob = None
        approval_prob = None

    
    if prediction == 1:
        st.success("Prediction: Approved")
    else:
        st.error("Prediction: Rejected")

    
    if approval_prob is not None:
        st.subheader("Prediction Confidence")
        st.write(f"Approval Probability: **{approval_prob:.2%}**")
        st.write(f"Rejection Probability: **{rejection_prob:.2%}**")
st.divider()
st.caption("Md Shafiul Alam / ID:S24011744")
st.caption("Wrexham University, Wrexham, Wales, UK")