import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Retention Desk", page_icon="📊", layout="centered")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600&family=Source+Sans+3:wght@400;600&display=swap');
.stApp, .stApp p, .stApp label, .stApp button { font-family: 'Source Sans 3', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Source Serif 4', Georgia, serif; color: #14263F; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 820px; padding-top: 3.5rem; }
.hero { background: #14263F; border-radius: 10px; padding: 2rem 2.25rem; margin-bottom: 1.5rem;
        border-bottom: 4px solid #B08D57; }
.stApp .hero h1 { color: #FFFFFF; margin: 0; padding: 0; font-size: 2.1rem; }
.stApp .hero p { color: #C9D4E3; margin: .5rem 0 0; font-size: 1.05rem; }
[data-testid="stForm"] { background: #FFFFFF; border: 1px solid #DCE1E8; border-radius: 10px; padding: 1.75rem; }
.result { background: #FFFFFF; border: 1px solid #DCE1E8; border-left: 6px solid; border-radius: 8px;
          padding: 1.25rem 1.5rem; margin-top: 1rem; color: #14263F; }
.result .score { font: 600 2.6rem 'Source Serif 4', Georgia, serif; }
.track { background: #E8ECF1; height: 8px; border-radius: 4px; margin: .5rem 0 .9rem; }
.track div { height: 8px; border-radius: 4px; }
</style>
<div class="hero">
  <h1>Customer Retention Desk</h1>
  <p>Enter a customer's details to estimate how likely they are to leave.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource          # load the model only once
def load():
    return joblib.load("churn_model.joblib")

bundle = load()
options = bundle["options"]

LABELS = {
    "gender": "Gender", "SeniorCitizen": "Senior citizen", "Partner": "Has a partner",
    "Dependents": "Has dependents", "PhoneService": "Phone service", "MultipleLines": "Multiple lines",
    "InternetService": "Internet service", "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup", "DeviceProtection": "Device protection",
    "TechSupport": "Tech support", "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
    "Contract": "Contract type", "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
}
GROUPS = {
    "Customer": ["gender", "SeniorCitizen", "Partner", "Dependents"],
    "Services": ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                 "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"],
    "Billing": ["Contract", "PaperlessBilling", "PaymentMethod"],
}

def pick(col, place):
    show = (lambda v: "Yes" if v == 1 else "No") if col == "SeniorCitizen" else str
    return place.selectbox(LABELS.get(col, col), options[col], format_func=show)

values = {}
with st.form("customer"):
    tabs = st.tabs(list(GROUPS))
    for tab, (group, cols) in zip(tabs, GROUPS.items()):
        with tab:
            grid = st.columns(2)
            for i, col in enumerate(cols):
                values[col] = pick(col, grid[i % 2])
            if group == "Billing":
                values["tenure"] = st.slider("Tenure (months)", 0, 72, 12)
                left, right = st.columns(2)
                values["MonthlyCharges"] = left.number_input("Monthly charges", 0.0, 200.0, 70.0)
                values["TotalCharges"] = right.number_input("Total charges", 0.0, 10000.0, 840.0)
    submitted = st.form_submit_button("Assess churn risk", type="primary", use_container_width=True)

if submitted:
    row = pd.DataFrame([values])[bundle["columns"]]
    p = bundle["model"].predict_proba(row)[0, 1]
    high = p >= bundle["threshold"]
    color = "#B42318" if high else "#1E7A55"
    title = "High risk of leaving" if high else "Low risk of leaving"
    advice = "Consider offering a retention deal." if high else "No action needed right now."
    st.markdown(f"""
    <div class="result" style="border-left-color:{color}">
      <div class="score" style="color:{color}">{p:.0%}</div>
      <div class="track"><div style="width:{p:.0%}; background:{color}"></div></div>
      <strong>{title}.</strong> {advice}
    </div>""", unsafe_allow_html=True)
