import streamlit as st
import requests

st.title("Fraud Detection Demo")
st.header("Input a Transaction")

amount = st.number_input("Transaction Amount", value=100.0)
timestamp = st.text_input("Timestamp (YYYY-MM-DD HH:MM:SS)")
button = st.button("Check Fraud Risk")

if button:
    payload = {
        "amount": amount,
        "timestamp": timestamp,
    }
    # Add more fields if you extend!
    response = requests.post("http://localhost:8000/predict", json=payload)
    if response.status_code == 200:
        out = response.json()
        st.success(f"Fraud Probability: {out['fraud_probability']:.2f}")
        st.write(f"Is Fraud: {'Yes' if out['is_fraud'] else 'No'}")
        st.json(out['feature_importance'])
    else:
        st.error("Request failed: " + response.text)
