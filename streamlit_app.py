import streamlit as st
import pandas as pd
import joblib

st.title("Titanic Survival Prediction – Logistic Regression")

# Load model + preprocess pipeline
model = joblib.load("titanic_model.pkl")
preprocess = joblib.load("titanic_preprocess.pkl")

st.header("Enter Passenger Details")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", 1, 100, 25)
fare = st.number_input("Fare", 0.0, 600.0, 32.0)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
parch = st.number_input("Parents/Children Aboard", 0, 10, 0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

# Convert to DataFrame
input_data = pd.DataFrame({
    "Pclass": [pclass],
    "Sex": [sex],
    "Age": [age],
    "Fare": [fare],
    "SibSp": [sibsp],
    "Parch": [parch],
    "Embarked": [embarked]
})

# Preprocess
input_processed = preprocess.transform(input_data)

# Predict
if st.button("Predict Survival"):
    prob = model.predict_proba(input_processed)[0][1]
    pred = model.predict(input_processed)[0]

    st.subheader("Prediction Result")
    st.write("Survived" if pred == 1 else "Did Not Survive")
    st.write(f"Probability of Survival: {prob:.3f}")