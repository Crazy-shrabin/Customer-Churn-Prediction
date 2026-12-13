import streamlit as st
import pandas as pd
import json

from model import train_model
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📊")

st.title("Customer Churn Prediction")
st.subheader("Machine Learning-Based Customer Retention System")
st.write("Analyze customer information and predict whether a customer is likely to leave or stay with the company.")
st.write("Enter customer details below to generate a churn prediction.")

@st.cache_resource
def load_model():
    df = pd.read_csv('training_data.csv')

    X = df.drop(columns=['churn'])
    y = df['churn']

    with open('model_config.json', 'r') as file:
        config = json.load(file)

    classifiers = {
        'LogisticRegression': LogisticRegression,
        'DecisionTreeClassifier': DecisionTreeClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'KNeighborsClassifier': KNeighborsClassifier,
        'SVC': SVC
    }

    classifier = classifiers[config['model']](**config['params'])

    return train_model(X, y, classifier)

final_pipeline = load_model()

st.success("Model trained successfully.")
st.subheader("Customer Demographics")

gender = st.selectbox("Gender", ["Male", "Female"])

senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
senior_citizen = 1 if senior_citizen == "Yes" else 0

partner = st.selectbox("Has Partner", ["No", "Yes"])

dependents = st.selectbox("Has Dependents", ["No", "Yes"])

st.subheader("Subscription and Services")

tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72)

phone_service = st.selectbox("Phone Service", ["Yes", "No"])

if phone_service == "Yes":
    multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No"])
else:
    multiple_lines = "No phone service"

internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

if internet_service != "No":
    online_security = st.selectbox("Online Security", ["Yes", "No"])
    online_backup = st.selectbox("Online Backup", ["Yes", "No"])
    device_protection = st.selectbox("Device Protection", ["Yes", "No"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No"])
    streaming_TV = st.selectbox("Streaming TV", ["Yes", "No"])
    streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No"])
else:
    online_security = "No internet service"
    online_backup = "No internet service"
    device_protection = "No internet service"
    tech_support = "No internet service"
    streaming_TV = "No internet service"
    streaming_movies = "No internet service"

contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

st.subheader("Billing and Payment")

paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

payment_method = st.selectbox("Payment Method", [
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)"
])

monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=50.0)

total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=0.0)

st.subheader("Input Validation")

if tenure < 0 or tenure > 72:
    st.error("Tenure must be between 0 and 72 months.")
    st.stop()

elif monthly_charges < 0 or total_charges < 0:
    st.error("Charges cannot be negative.")
    st.stop()

elif tenure == 0 and total_charges > 0:
    st.error("Customers with zero tenure should have zero total charges.")
    st.stop()

elif tenure > 0 and total_charges == 0:
    st.error("Existing customers should have accumulated charges.")
    st.stop()

else:
    st.success("Customer input values are valid.")

customer_data = pd.DataFrame([{
    'gender': gender,
    'senior_citizen': senior_citizen,
    'partner': partner,
    'dependents': dependents,
    'tenure': tenure,
    'phone_service': phone_service,
    'multiple_lines': multiple_lines,
    'internet_service': internet_service,
    'online_security': online_security,
    'online_backup': online_backup,
    'device_protection': device_protection,
    'tech_support': tech_support,
    'streaming_TV': streaming_TV,
    'streaming_movies': streaming_movies,
    'contract': contract,
    'paperless_billing': paperless_billing,
    'payment_method': payment_method,
    'monthly_charges': monthly_charges,
    'total_charges': total_charges
}])

st.subheader("Customer Information")
st.dataframe(customer_data)

if st.button("Predict Churn"):
    st.info("Generating customer churn prediction...")