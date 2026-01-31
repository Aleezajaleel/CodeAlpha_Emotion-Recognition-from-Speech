import streamlit as st
import numpy as np
import joblib
import os

st.set_page_config(page_title="Emotion Recognition", layout="centered")
st.title("🎙 Emotion Recognition from Speech")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "model", "emotion_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "model", "scaler.pkl"))
encoder = joblib.load(os.path.join(BASE_DIR, "model", "encoder.pkl"))

st.subheader("🔍 Enter MFCC Features")

with st.form("emotion_form"):
    mfcc1 = st.number_input("MFCC 1", value=20.0)
    mfcc2 = st.number_input("MFCC 2", value=10.0)
    mfcc3 = st.number_input("MFCC 3", value=5.0)
    mfcc4 = st.number_input("MFCC 4", value=7.0)

    submit = st.form_submit_button("Predict Emotion")

if submit:
    data = np.array([[mfcc1, mfcc2, mfcc3, mfcc4]])
    data_scaled = scaler.transform(data)
    result = model.predict(data_scaled)
    emotion = encoder.inverse_transform(result)[0]

    st.success(f"🎭 Detected Emotion: **{emotion.upper()}**")
