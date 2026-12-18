"""Streamlit demo for the SMS spam classifier.
Run from the project root:  streamlit run app.py

"""

import joblib
import streamlit as st

MODEL_PATH = "models/spam_model.joblib"

@st.cache_resource
def load_model():

    # load the saved pipeline from MODEL_PATH and return it
    return joblib.load(MODEL_PATH)

st.title("📩 SMS Spam Detector")
st.caption("TF-IDF + Naive Bayes · trained on the UCI SMS Spam Collection")

message = st.text_area("Paste the text over here")

threshold = st.slider("Spam threshold", 0.1, 0.9, 0.5, 0.05)

if st.button("Check"):

    # if message is empty or only space is there
    if not message.strip():
        st.warning("Please type a message first")
        st.stop()

    # Load model
    model = load_model()

    # Predicting Probability
    spam_prob = model.predict_proba([message])[0][1]

    # Predicting if it is spam or not
    if spam_prob >= threshold:
        st.error("🚫 Spam")
    else:
        st.success("✅ Not spam")

    # Showing Probability as percentage
    st.metric("Spam probability", f"{spam_prob:.1%}")
    