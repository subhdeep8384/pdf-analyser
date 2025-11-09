import streamlit as st 
import pandas as pd 
import joblib 
import numpy as np


model = joblib.load("KNN_heart.pkl")
scaler = joblib.load("scaler.pkl")
expected_columns = joblib.load("columns.pkl")



st.title("❤️ Heart Disease Prediction App")

st.write("Enter patient details below to predict whether they have heart disease.")

age = st.number_input("Age", min_value=1, max_value=120, value=50)
sex = st.selectbox("Sex", [0, 1])  # 0 = female, 1 = male
restbp = st.number_input("Resting Blood Pressure (RestBP)", min_value=50, max_value=250, value=120)
chol = st.number_input("Serum Cholestoral in mg/dl (Chol)", min_value=100, max_value=600, value=200)
fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (Fbs)", [0, 1])
restecg = st.selectbox("Resting ECG results (RestECG)", [0, 1, 2])
maxhr = st.number_input("Maximum Heart Rate (MaxHR)", min_value=60, max_value=250, value=150)
exang = st.selectbox("Exercise Induced Angina (ExAng)", [0, 1])
oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=10.0, step=0.1, value=1.0)
slope = st.selectbox("Slope of peak exercise ST segment (Slope)", [1, 2, 3])

# Chest pain (one-hot encoded)
st.markdown("### Chest Pain Type (select one)")
chestpain_type = st.radio(
    "Chest Pain",
    options=["asymptomatic", "nonanginal", "nontypical", "typical"]
)

cp_asym = 1 if chestpain_type == "asymptomatic" else 0
cp_nonang = 1 if chestpain_type == "nonanginal" else 0
cp_nontyp = 1 if chestpain_type == "nontypical" else 0
cp_typ = 1 if chestpain_type == "typical" else 0



if st.button("Predict"):
    
    features = np.array([[
        age, sex, restbp, chol, fbs, restecg,
        maxhr, exang, oldpeak, slope,
        cp_asym, cp_nonang, cp_nontyp, cp_typ
    ]])

    prediction = model.predict(features)
    if prediction[0] == 1:
        st.error("⚠️ The model predicts: **Heart Disease Detected**")
    else:
        st.success("✅ The model predicts: **No Heart Disease**")
