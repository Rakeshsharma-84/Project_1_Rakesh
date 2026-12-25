import streamlit as st
import pandas as pd
import numpy as np
import joblib

heart_failure_model = joblib.load('heart_failure_model.pkl')
heart_failure_scaler = joblib.load('scaler.pkl')

st.title("Heart Failure Prediction App")

age=st.slider("Age", 20, 100, 50)
anaemia=st.selectbox("Anaemia (0: No, 1: Yes)", [0, 1])
creatinine= st.number_input("Creatinine Phosphokinase (CPK) Level", min_value=0, max_value=10000, value=100)    
diabetes=st.radio("Diabetes (0: No, 1: Yes)", [0, 1])
ef=st.number_input("Ejection Fraction (%)", min_value=0, max_value=100, value=50)
HBP=st.radio("High Blood Pressure (0: No, 1: Yes)", [0, 1])
platelets=st.number_input("Platelets Count (per microliter)", min_value=0, max_value=1000000, value=250000)
serum_creatinine=st.number_input("Serum Creatinine (mg/dL)", min_value=0.0, max_value=20.0, value=1.0)
serum_sodium=st.number_input("Serum Sodium (mEq/L)", min_value=0, max_value=200, value=135)
gender=st.radio("Gender (0: Female, 1: Male)", [0, 1])
smoking=st.radio("Smoking (0: No, 1: Yes)", [0, 1])
time=st.number_input("Follow-up Period (days)", min_value=0, max_value=5000, value=100)

if st.button("Predict"):
    heart_input = np.array([[age, anaemia, creatinine, diabetes, ef, HBP, platelets, serum_creatinine, serum_sodium, gender, smoking, time]])
    scaled_input = heart_failure_scaler.transform(heart_input)
    prediction = heart_failure_model.predict(scaled_input)
    if prediction[0] == 1:
        st.success("The patient is at high risk of heart failure.")
    else:
        st.success("The patient is at low risk of heart failure.")
