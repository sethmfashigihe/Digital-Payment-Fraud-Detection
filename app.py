import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

st.set_page_config(page_title="Fraud Detection App", page_icon="🚨", layout="wide")

st.title("Digital Payment Fraud Detection Dashboard")
st.markdown("""
This application predicts whether a digital payment transaction is **Fraudulent** or **Legitimate** using a trained Machine Learning model.
""")

# Load the model and preprocessors
@st.cache_resource
def load_model():
    model_path = 'fraud_detection_model.pkl'
    if not os.path.exists(model_path):
        return None
    return joblib.load(model_path)

model_data = load_model()

if model_data is None:
    st.error("⚠️ Model file 'fraud_detection_model.pkl' not found. Please ensure the model is trained and the file exists in the directory.")
    st.stop()

model = model_data['model']
scaler = model_data['scaler']
encoders = model_data['encoders']
feature_names = model_data['feature_names']
categorical_cols = model_data['categorical_cols']

st.header("Transaction Details")

# Create input fields based on features
col1, col2, col3 = st.columns(3)

with col1:
    transaction_amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=1500.0, step=100.0)
    transaction_type = st.selectbox("Transaction Type", encoders['transaction_type'].classes_)
    payment_mode = st.selectbox("Payment Mode", encoders['payment_mode'].classes_)
    device_type = st.selectbox("Device Type", encoders['device_type'].classes_)

with col2:
    device_location = st.selectbox("Device Location", encoders['device_location'].classes_)
    account_age_days = st.number_input("Account Age (Days)", min_value=0, value=365)
    transaction_hour = st.slider("Transaction Hour", 0, 23, 14)
    previous_failed_attempts = st.number_input("Previous Failed Attempts", min_value=0, value=0, max_value=20)

with col3:
    avg_transaction_amount = st.number_input("Average Transaction Amount ($)", min_value=0.0, value=1000.0, step=100.0)
    is_international = st.selectbox("Is International Transaction?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    ip_risk_score = st.slider("IP Risk Score", 0.0, 1.0, 0.5, step=0.01)
    login_attempts_last_24h = st.number_input("Login Attempts (Last 24h)", min_value=1, value=1, max_value=50)

st.markdown("---")

if st.button("🔍 Predict Transaction Risk", use_container_width=True, type="primary"):
    # Create input dataframe
    input_dict = {
        'transaction_amount': [transaction_amount],
        'transaction_type': [transaction_type],
        'payment_mode': [payment_mode],
        'device_type': [device_type],
        'device_location': [device_location],
        'account_age_days': [account_age_days],
        'transaction_hour': [transaction_hour],
        'previous_failed_attempts': [previous_failed_attempts],
        'avg_transaction_amount': [avg_transaction_amount],
        'is_international': [is_international],
        'ip_risk_score': [ip_risk_score],
        'login_attempts_last_24h': [login_attempts_last_24h]
    }
    
    input_df = pd.DataFrame(input_dict)
    
    # Ensure column order matches training data
    input_df = input_df[feature_names]
    
    try:
        # Preprocess categoricals
        for col in categorical_cols:
            input_df[col] = encoders[col].transform(input_df[col])
            
        # Scale numericals
        input_scaled = scaler.transform(input_df)
        
        # Predict
        prediction = model.predict(input_scaled)[0]
        probabilities = model.predict_proba(input_scaled)[0]
        fraud_prob = probabilities[1]
        
        # Display Result
        st.subheader("Prediction Result")
        
        if prediction == 1:
            st.error(f"🚨 **FRAUD DETECTED**")
            st.warning(f"Risk Probability: **{fraud_prob:.2%}**")
            st.progress(float(fraud_prob))
            st.info("Recommendation: Block the transaction and flag the account for review.")
        else:
            st.success(f"✅ **LEGITIMATE TRANSACTION**")
            st.info(f"Risk Probability: **{fraud_prob:.2%}**")
            st.progress(float(fraud_prob))
            st.info("Recommendation: Allow the transaction to proceed.")
            
    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
