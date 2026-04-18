import streamlit as st
import pickle
import numpy as np

# Load model and encoders
model = pickle.load(open("../model/layoff_model.pkl", "rb"))
encoders = pickle.load(open("../model/encoders.pkl", "rb"))

st.title("🏢 Company Layoff Risk Predictor")

funding = st.number_input("Funding (Million $)")
revenue = st.number_input("Revenue Growth %")
employees = st.number_input("Employee Count")

hiring = st.selectbox("Hiring Trend", ["Hiring", "Freeze", "Firing"])
industry = st.selectbox("Industry", ["Tech", "Retail", "Startup", "Finance"])
profit = st.selectbox("Profit Status", ["Profit", "Loss"])
market = st.selectbox("Market Condition", ["Bull", "Stable", "Bear"])

if st.button("Predict Layoff Risk"):

    hiring_enc = encoders["hiring_trend"].transform([hiring])[0]
    industry_enc = encoders["industry"].transform([industry])[0]
    profit_enc = encoders["profit_status"].transform([profit])[0]
    market_enc = encoders["market_condition"].transform([market])[0]

    data = np.array([[funding, revenue, employees,
                      hiring_enc, industry_enc, profit_enc, market_enc]])

    prediction = model.predict(data)
    risk = encoders["layoff_risk"].inverse_transform(prediction)

    st.success(f"Layoff Risk: {risk[0]}")