import streamlit as st
import pandas as pd
import joblib
import os

# 1. Load the trained model safely
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.abspath(os.path.join(BASE_DIR, "../models/final_model.pkl"))
model = joblib.load(model_path)

expected_features = model.feature_names_in_

st.set_page_config(page_title="❤️ Heart Disease Prediction", layout="centered")

# 2. App Title
st.title("❤️ Heart Disease Prediction App")
st.write("Provide patient details to predict the risk of heart disease.")

# 3. Collect Inputs (only 10 selected features)
st.subheader("🧑 Patient Information")

age = st.slider("Age", 20, 100, 50)

# Properly map categorical selections to numeric values
sex = st.selectbox("Sex", options=["Male", "Female"])
sex = 1 if sex == "Male" else 0

cp = st.selectbox(
    "Chest Pain Type",
    options=["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
)
cp_map = {"Typical Angina": 0, "Atypical Angina": 1, "Non-anginal Pain": 2, "Asymptomatic": 3}
cp = cp_map[cp]

fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=["True", "False"])
fbs = 1 if fbs == "True" else 0

restecg = st.selectbox(
    "Resting ECG Results",
    options=["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"]
)
restecg_map = {"Normal": 0, "ST-T Abnormality": 1, "Left Ventricular Hypertrophy": 2}
restecg = restecg_map[restecg]

thalach = st.slider("Maximum Heart Rate Achieved", 70, 210, 150)

exang = st.selectbox("Exercise Induced Angina", options=["Yes", "No"])
exang = 1 if exang == "Yes" else 0

oldpeak = st.slider("ST Depression Induced by Exercise", 0.0, 6.5, 1.0, step=0.1)

ca = st.slider("Number of Major Vessels (0-3)", 0, 3, 0)

thal = st.selectbox("Thalassemia", options=["Normal", "Fixed Defect", "Reversible Defect"])
thal_map = {"Normal": 1, "Fixed Defect": 2, "Reversible Defect": 3}
thal = thal_map[thal]

# 4. Prepare DataFrame with correct feature names
input_data = pd.DataFrame([[
    age, sex, cp, fbs, restecg,
    thalach, exang, oldpeak, ca, thal
]], columns=expected_features)

# 5. Prediction
if st.button("🔮 Predict"):
    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]

    st.subheader("📊 Prediction Result")
    if prediction == 0:
        st.success("✅ No Heart Disease Detected")
    else:
        st.error(f"⚠️ Heart Disease Detected (Class {prediction})")

    # Show probabilities
    st.write("### Probability Distribution")
    probs_df = pd.DataFrame([probs], columns=[f"Class {c}" for c in range(len(probs))])
    st.bar_chart(probs_df.T)