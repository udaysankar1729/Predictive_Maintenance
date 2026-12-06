import streamlit as st
import pandas as pd
import joblib
import os

# Configure Streamlit page layout
st.set_page_config(
    page_title="Predictive Engine Maintenance",
    page_icon="🚗",
    layout="centered"
)

# Main Title and Description
st.title("🚗 Predictive Engine Maintenance Indicator")
st.markdown("""
This application leverages machine learning to predict whether an engine requires proactive maintenance 
based on real-time sensor operating parameters.
""")

# Load the trained model pipeline
model_path = 'best_model.pkl'

@st.cache_resource
def load_model(path):
    if os.path.exists(path):
        try:
            payload = joblib.load(path)
            return payload
        except Exception as e:
            st.error(f"Error loading the model file: {e}")
            return None
    else:
        # Fallback if the script is executed from a different directory
        alternative_path = os.path.join(os.path.dirname(__file__), 'best_model.pkl')
        if os.path.exists(alternative_path):
            return joblib.load(alternative_path)
        return None

payload = load_model(model_path)

if payload is None:
    st.error("⚠️ Trained model pipeline file (`best_model.pkl`) not found! Please place it in the same directory.")
else:
    model = payload['model']
    feature_names = payload['feature_names']
    model_name = payload.get('model_name', 'Trained Classifier')

    st.sidebar.header("⚙️ Engine Operating Parameters")
    st.sidebar.markdown("Adjust the slider controls below to match the active sensor readings:")

    # Dynamic sliders for user sensor inputs
    engine_rpm = st.sidebar.slider("Engine Speed (RPM)", min_value=100, max_value=3000, value=800, step=50)
    lub_oil_pressure = st.sidebar.slider("Lubricating Oil Pressure (bar/kPa)", min_value=0.0, max_value=10.0, value=3.2, step=0.1)
    fuel_pressure = st.sidebar.slider("Fuel Pressure (bar/kPa)", min_value=0.0, max_value=25.0, value=6.5, step=0.1)
    coolant_pressure = st.sidebar.slider("Coolant Pressure (bar/kPa)", min_value=0.0, max_value=10.0, value=2.5, step=0.1)
    lub_oil_temp = st.sidebar.slider("Lubricating Oil Temp (°C)", min_value=60.0, max_value=100.0, value=77.5, step=0.5)
    coolant_temp = st.sidebar.slider("Coolant Temperature (°C)", min_value=50.0, max_value=200.0, value=80.0, step=0.5)

    # Build the input DataFrame precisely with original training features
    input_data = pd.DataFrame([[
        engine_rpm, lub_oil_pressure, fuel_pressure, coolant_pressure, lub_oil_temp, coolant_temp
    ]], columns=feature_names)

    st.subheader("📊 Current Input Sensor Status")
    st.dataframe(input_data)

    # Trigger Prediction on user request
    if st.button("Run Predictive Health Analysis", type="primary"):
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0] if hasattr(model, "predict_proba") else None

        st.markdown("--- ")
        st.subheader("🎯 Prognosis Result")
        
        if prediction == 1:
            st.error("🚨 **Engine Status: FAULTY / RISK DETECTED**")
            st.markdown("**Recommendation**: The engine is showing abnormal thermodynamic patterns. Schedule immediate inspection or service before operation.")
        else:
            st.success("✅ **Engine Status: NORMAL / HEALTHY**")
            st.markdown("**Recommendation**: Engine parameters are operating safely within normal ranges. Normal operations may continue.")

        if prediction_proba is not None:
            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Probability of Normal Operation", value=f"{prediction_proba[0]*100:.2f}%")
            with col2:
                st.metric(label="Probability of Critical Fault", value=f"{prediction_proba[1]*100:.2f}%")

    st.sidebar.markdown(f"*Currently running loaded `{model_name}`.*")
