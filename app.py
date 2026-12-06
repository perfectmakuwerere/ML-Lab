"""
app.py - Streamlit demo: enter a customer, get their churn risk.

Run locally from the repo root:
    streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/best_model.joblib"

st.set_page_config(page_title="Customer Churn Risk", page_icon="📉")


# Load the model ONCE and reuse it. Without the cache, Streamlit would reload
# it every time the user changes a single input (it reruns the whole script).
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()

st.title("📉 Customer Churn Risk")
st.write(
    "Enter a telecom customer's details to estimate how likely they are to cancel. "
    "Model: logistic regression trained on the IBM Telco dataset (7,043 customers), "
    "cross-validated PR-AUC 0.67 vs 0.27 for a no-skill baseline."
)

# ---------------------------------------------------------------------------
# Inputs: one widget per column the model expects
# ---------------------------------------------------------------------------
st.subheader("Account")
c1, c2, c3 = st.columns(3)
tenure = c1.slider("Tenure (months)", 0, 72, 12)
contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
monthly = c3.number_input("Monthly charges ($)", 18.0, 120.0, 70.0, step=1.0)

c1, c2 = st.columns(2)
payment = c1.selectbox("Payment method", [
    "Electronic check", "Mailed check",
    "Bank transfer (automatic)", "Credit card (automatic)",
])
paperless = c2.radio("Paperless billing", ["Yes", "No"], horizontal=True)

st.subheader("Services")
c1, c2 = st.columns(2)
phone = c1.radio("Phone service", ["Yes", "No"], horizontal=True)
internet = c2.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

has_internet = internet != "No"
addons = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
          "TechSupport", "StreamingTV", "StreamingMovies"]
chosen = st.multiselect(
    "Internet add-ons", addons, disabled=not has_internet,
    help="Only available with internet service",
)
multiple_lines = st.checkbox("Multiple phone lines", disabled=phone == "No")

st.subheader("Household")
c1, c2, c3, c4 = st.columns(4)
gender = c1.selectbox("Gender", ["Female", "Male"])
senior = c2.selectbox("Senior citizen", ["No", "Yes"])
partner = c3.selectbox("Partner", ["No", "Yes"])
dependents = c4.selectbox("Dependents", ["No", "Yes"])

# ---------------------------------------------------------------------------
# Build ONE row in exactly the format clean() produces, then predict
# ---------------------------------------------------------------------------
def addon_value(name: str) -> str:
    if not has_internet:
        return "No internet service"
    return "Yes" if name in chosen else "No"


customer = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": senior,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": ("No phone service" if phone == "No"
                      else "Yes" if multiple_lines else "No"),
    "InternetService": internet,
    **{name: addon_value(name) for name in addons},
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    # Approximation: we don't ask for the full billing history
    "TotalCharges": monthly * tenure,
}])

risk = model.predict_proba(customer)[0, 1]   # column 1 = probability of churn

st.divider()
st.subheader("Result")
if risk >= 0.6:
    st.error(f"**High risk** — churn score {risk:.0%}")
elif risk >= 0.35:
    st.warning(f"**Medium risk** — churn score {risk:.0%}")
else:
    st.success(f"**Low risk** — churn score {risk:.0%}")
st.progress(float(risk))

st.caption(
    "The score ranks customers by risk. It is not yet calibrated, so treat it as "
    "a relative score rather than an exact probability. Built by Perfect-Princess "
    "Makuwerere."
)