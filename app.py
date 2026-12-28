"""Streamlit app: Predictive Maintenance (machine failure prediction).
Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st
from train_model import FEATURES, THRESHOLD, add_features

st.set_page_config(page_title="Predictive Maintenance", page_icon="🏭")


@st.cache_resource
def load_model():
    return joblib.load("model.pkl")


st.title("🏭 Predictive Maintenance")
st.write(
    "This app predicts whether a machine is likely to **fail** from its "
    "sensor readings. Model: tuned **HistGradientBoosting**, trained exactly "
    "as in the project notebook. A failure is flagged when the predicted "
    f"probability reaches the chosen threshold of **{THRESHOLD}**."
)

with st.sidebar:
    st.header("Model performance (from MDD report)")
    st.metric("Test precision", "0.966")
    st.metric("Test recall", "0.838")
    st.metric("Test F1-score", "0.898")
    st.metric("Test PR-AUC", "0.927")
    st.info("On the test set the model caught 57 of 68 failures with only "
            "2 false alarms (threshold 0.85, chosen on validation data).")

st.subheader("Enter machine sensor readings")
col1, col2 = st.columns(2)
with col1:
    machine_type = st.selectbox("Product type", ["L", "M", "H"],
                                help="L = low, M = medium, H = high quality variant")
    air_temp = st.number_input("Air temperature [K]", 290.0, 320.0, 300.0, step=0.1)
    process_temp = st.number_input("Process temperature [K]", 300.0, 330.0, 310.0, step=0.1)
with col2:
    speed = st.number_input("Rotational speed [rpm]", 1000, 3000, 1500, step=10)
    torque = st.number_input("Torque [Nm]", 0.0, 100.0, 40.0, step=0.5)
    tool_wear = st.number_input("Tool wear [min]", 0, 300, 100, step=5)

if st.button("Predict failure risk", type="primary"):
    row = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
    }])
    X = add_features(row)[FEATURES]
    proba = float(load_model().predict_proba(X)[0, 1])
    st.metric("Failure probability", f"{proba:.1%}")
    st.progress(min(proba, 1.0))
    if proba >= THRESHOLD:
        st.error(f"⚠️ FAILURE LIKELY — probability {proba:.1%} is at or above "
                 f"the {THRESHOLD} threshold. Schedule maintenance.")
    else:
        st.success(f"✅ No failure predicted — probability {proba:.1%} is below "
                   f"the {THRESHOLD} threshold.")
    st.caption("Engineered features used by the model: temperature difference, "
               "mechanical power and tool wear × torque (computed automatically).")

st.divider()
st.caption("Capstone project by Mahima J. Patel. Full details: "
           "Predictive_Maintenance_MDD_Report.pdf in this folder. "
           "Retrain anytime with: python train_model.py")
