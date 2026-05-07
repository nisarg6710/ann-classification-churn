import pickle

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf


MODEL_PATH = "pickle-files-2/regression_model.h5"
LABEL_ENCODER_PATH = "pickle-files-2/label_encoder_gender.pkl"
ONEHOT_ENCODER_PATH = "pickle-files-2/onehot_encoder_geo.pkl"
SCALER_PATH = "pickle-files-2/scaler.pkl"

st.set_page_config(page_title="Salary Regression", layout="centered")


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    with open(LABEL_ENCODER_PATH, "rb") as file:
        label_encoder_gender = pickle.load(file)

    with open(ONEHOT_ENCODER_PATH, "rb") as file:
        onehot_encoder_geo = pickle.load(file)

    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)

    return model, label_encoder_gender, onehot_encoder_geo, scaler


def as_dense_array(encoded_values):
    if hasattr(encoded_values, "toarray"):
        return encoded_values.toarray()
    return np.asarray(encoded_values)


model, label_encoder_gender, onehot_encoder_geo, scaler = load_artifacts()

st.title("Estimated Salary Prediction")
st.write("Enter the customer details below to predict the estimated salary.")

with st.form("salary_prediction_form"):
    geography = st.selectbox("Geography", onehot_encoder_geo.categories_[0])
    gender = st.selectbox("Gender", label_encoder_gender.classes_)

    col1, col2 = st.columns(2)
    with col1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
        age = st.slider("Age", min_value=18, max_value=92, value=35)
        tenure = st.slider("Tenure", min_value=0, max_value=10, value=5)
        balance = st.number_input("Balance", min_value=0.0, value=0.0, step=1000.0)

    with col2:
        num_of_products = st.slider("Number of Products", min_value=1, max_value=4, value=1)
        has_cr_card = st.selectbox("Has Credit Card", [0, 1], format_func=lambda x: "Yes" if x else "No")
        is_active_member = st.selectbox(
            "Is Active Member",
            [0, 1],
            format_func=lambda x: "Yes" if x else "No",
        )
        exited = st.selectbox("Exited", [0, 1], format_func=lambda x: "Yes" if x else "No")

    submitted = st.form_submit_button("Predict Salary")

if submitted:
    input_data = pd.DataFrame(
        {
            "CreditScore": [credit_score],
            "Gender": [label_encoder_gender.transform([gender])[0]],
            "Age": [age],
            "Tenure": [tenure],
            "Balance": [balance],
            "NumOfProducts": [num_of_products],
            "HasCrCard": [has_cr_card],
            "IsActiveMember": [is_active_member],
            "Exited": [exited],
        }
    )

    geo_encoded = onehot_encoder_geo.transform([[geography]])
    geo_encoded_df = pd.DataFrame(
        as_dense_array(geo_encoded),
        columns=onehot_encoder_geo.get_feature_names_out(["Geography"]),
    )

    input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)
    input_data_scaled = scaler.transform(input_data)

    prediction = model.predict(input_data_scaled, verbose=0)
    predicted_salary = float(prediction[0][0])

    st.subheader("Prediction")
    st.success(f"Estimated Salary: ${predicted_salary:,.2f}")
