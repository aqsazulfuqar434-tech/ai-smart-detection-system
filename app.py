
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import ipaddress
from urllib.parse import urlparse
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="AI Smart Detection System",
    page_icon="🤖",
    layout="wide"
)

@st.cache_resource
def load_models():
    with open("phishing_detection_model_compressed.pkl", "rb") as f:
        phishing_model = pickle.load(f)

    with open("phishing_feature_columns.pkl", "rb") as f:
        phishing_columns = pickle.load(f)

    with open("fake_news_detection_model.pkl", "rb") as f:
        fake_model = pickle.load(f)

    with open("fake_news_tfidf_vectorizer.pkl", "rb") as f:
        fake_vectorizer = pickle.load(f)

    plant_model = tf.keras.models.load_model(
        "plant_disease_detection_final.keras"
    )

    return (
        phishing_model,
        phishing_columns,
        fake_model,
        fake_vectorizer,
        plant_model
    )

def extract_url_features(url):
    url = str(url).strip()

    if not url.startswith(("http://", "https://")):
        url = "http://" + url

    parsed = urlparse(url)
    domain = parsed.netloc.split("@")[-1].split(":")[0].lower()

    try:
        ipaddress.ip_address(domain)
        is_ip = 1
    except ValueError:
        is_ip = 0

    domain_parts = domain.split(".")
    tld = domain_parts[-1] if domain_parts else ""

    url_length = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)

    obfuscated = re.findall(r"%[0-9a-fA-F]{2}", url)

    special_chars = sum(
        not c.isalnum() and c not in ":/?#[]@!$&'()*+,;=%._-"
        for c in url
    )

    return {
        "URLLength": url_length,
        "DomainLength": len(domain),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": max(len(domain_parts) - 2, 0),
        "HasObfuscation": int(len(obfuscated) > 0),
        "NoOfObfuscatedChar": len(obfuscated),
        "ObfuscationRatio": len(obfuscated) / max(url_length, 1),
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / max(url_length, 1),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / max(url_length, 1),
        "NoOfEqualsInURL": url.count("="),
        "NoOfQMarkInURL": url.count("?"),
        "NoOfAmpersandInURL": url.count("&"),
        "NoOfOtherSpecialCharsInURL": special_chars,
        "SpacialCharRatioInURL": special_chars / max(url_length, 1),
        "IsHTTPS": int(parsed.scheme == "https")
    }

st.title("🤖 AI Smart Detection System")
st.write(
    "An AI-based system for Phishing Website, "
    "Fake News, and Plant Disease Detection."
)

try:
    (
        phishing_model,
        phishing_columns,
        fake_model,
        fake_vectorizer,
        plant_model
    ) = load_models()

    st.success("All three AI models loaded successfully!")

except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

choice = st.sidebar.selectbox(
    "Choose an AI Detection System",
    [
        "Phishing Website Detection",
        "Fake News Detection",
        "Plant Disease Detection"
    ]
)

if choice == "Phishing Website Detection":
    st.header("🌐 Phishing Website Detection")

    url = st.text_input("Enter a website URL")

    if st.button("Check Website"):
        if url.strip():
            features = extract_url_features(url)
            input_data = pd.DataFrame([features])
            input_data = input_data[phishing_columns]

            prediction = phishing_model.predict(input_data)[0]

            if prediction == 1:
                st.error("Warning: This website is classified as Phishing!")
            else:
                st.success("This website is classified as Legitimate.")
        else:
            st.warning("Please enter a website URL.")

elif choice == "Fake News Detection":
    st.header("📰 Fake News Detection")

    news = st.text_area("Paste your news text here")

    if st.button("Check News"):
        if news.strip():
            transformed = fake_vectorizer.transform([news])
            prediction = fake_model.predict(transformed)[0]

            if str(prediction).lower() in ["0", "fake"]:
                st.error("Prediction: Fake News")
            else:
                st.success("Prediction: Real News")
        else:
            st.warning("Please enter some news text.")

elif choice == "Plant Disease Detection":
    st.header("🌱 Plant Disease Detection")

    uploaded_image = st.file_uploader(
        "Upload a plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded Plant Image")

        if st.button("Detect Plant Disease"):
            resized = image.resize((224, 224))
            image_array = np.array(resized, dtype=np.float32)
            image_array = np.expand_dims(image_array, axis=0)

            predictions = plant_model.predict(image_array)
            predicted_class = int(np.argmax(predictions[0]))

            st.write("Predicted class number:", predicted_class)
            st.success(
                "Prediction completed! "
                "Class-name mapping will be added next."
            )
