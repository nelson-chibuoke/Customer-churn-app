import streamlit as st
import pandas as pd
import joblib

model = joblib.load('Churn_model.pkl')
encoder = joblib.load('encoder.pkl')
st.set_page_config(page_title="Customer Churn Prediction")

st.title("CHURN PREDICTION APP")
st.write("Enter the customers details and then click predict to see the probability of the customer staying or churning.")

#Collects Inputs
gender = st.selectbox("Select your Gender", ["Male", "Female"])

SeniorCitizen = st.selectbox("Is the customer a Senior citizen", ["Yes", "No"])

Partner = st.selectbox(" Does the customer have a Partner", ["Yes", "No"])

Dependents = st.selectbox("Does the customer have dependents", ["Yes", "No"])

tenure = st.number_input("Enter number of years using service")

PhoneService = st.selectbox("Does customer use Phone Service ", ["Yes", "No"])

MultipleLines = st.selectbox('Does Customer have multiple lines', ["Yes", "No", "No Phone Service"])

InternetService = st.selectbox(" What internet service does the customer use", ["DSL", "No", "Fiber optic"])

OnlineSecurity = st.selectbox("Select Customer's online security status", ["Yes", "No", "No internet service"])

OnlineBackup = st.selectbox("Does Customer have online backup", ["Yes", "No", "No interner service"])

DeviceProtection = st.selectbox("Is the customer's device protected", ["Yes", "No", "No interner service"])

TechSupport = st.selectbox("Does the Customer use Tech Support", ["Yes", "No", "No interner service"])

StreamingTV = st.selectbox("Does the Customer stream TV", ["Yes", "No", "No interner service"])

StreamingMovies = st.selectbox("Does the Customer stream Movies", ["Yes", "No", "No interner service"])

Contract = st.selectbox("Select Customer's contract", ["Month-to-month", "One year", "Two year"])

PaperlessBilling = st.selectbox("Does the customer use Paperless billing", ["Yes", "No"])

PaymentMethod = st.selectbox("Select customer's payment method ", ["Electronic check", "Mailed check", "Bank transfer (automatic)"])

MonthlyCharges = st.number_input("Enter Customer's Monthly Charges (e.g: 70.0)")

TotalCharges = st.number_input("Enter Customer's Total Charges (e.g: 1700.0)")

if st.button("Click to predict"):
    new_customer = pd.DataFrame({
        "gender": [gender],
        "SeniorCitizen": [SeniorCitizen],
        "Partner": [Partner],
        "Dependents": [Dependents],
        "tenure": [tenure],
        "PhoneService": [PhoneService],
        "MultipleLines": [MultipleLines],
        "InternetService": [InternetService],
        "OnlineSecurity": [OnlineSecurity],
        "OnlineBackup": [OnlineBackup],
        "DeviceProtection": [DeviceProtection],
        "TechSupport": [TechSupport],
        "StreamingTV": [StreamingTV],
        "StreamingMovies": [StreamingMovies],
        "Contract": [Contract],
        "PaperlessBilling": [PaperlessBilling],
        "PaymentMethod": [PaymentMethod],
        "MonthlyCharges": [MonthlyCharges],
        "TotalCharges": [TotalCharges]

    })
    cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', ]
    encoded_cols = encoder.transform(new_customer[cols])
    encoded_df = pd.DataFrame(encoded_cols, columns=encoder.get_feature_names_out())

    final_columns = pd.concat([new_customer[['tenure', 'MonthlyCharges', 'TotalCharges']].reset_index(drop=True), encoded_df.reset_index(drop=True),], axis=1)

    prediction = model.predict(final_columns)[0]
    probabilty = model.predict_proba(final_columns)[0][1]

    if prediction == 1:
        st.success(f"Likely to leave: {probabilty:.0%}")
    elif prediction == 0:
        st.success(f"Likely to Stay: {probabilty:.0%}")
    else:
        print("Error Predicting new_customer")
        