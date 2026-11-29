
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import ipaddress
import zlib
import gzip
import bz2
import lzma

from urllib.parse import urlparse
from PIL import Image
import tensorflow as tf


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AURA-AI | Intelligent Detection",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# AURA-AI CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #25205b 0%, transparent 35%),
        radial-gradient(circle at 90% 20%, #123b60 0%, transparent 35%),
        linear-gradient(135deg, #080d20, #11132f 55%, #071b2c);
    color: #f5f5ff;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

h1, h2, h3, p, label {
    color: #f5f5ff !important;
}

.aura-title {
    text-align: center;
    font-size: 65px;
    font-weight: 900;
    letter-spacing: 5px;
    background: linear-gradient(
        90deg,
        #62d8ff,
        #a78bfa,
        #ff8bd1
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    padding: 10px;
}

.aura-subtitle {
    text-align: center;
    font-size: 19px;
    color: #c7d2fe !important;
    margin-bottom: 35px;
}

.hero {
    background: linear-gradient(
        120deg,
        rgba(93, 63, 211, 0.35),
        rgba(0, 183, 212, 0.25)
    );
    border: 1px solid rgba(113, 218, 255, 0.4);
    border-radius: 25px;
    padding: 35px;
    text-align: center;
    margin: 20px 0 30px 0;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.25);
}

.hero h2 {
    font-size: 32px;
    color: white !important;
}

.hero p {
    font-size: 17px;
    color: #e0e7ff !important;
}

.feature-card {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(155, 190, 255, 0.25);
    border-radius: 20px;
    padding: 23px;
    min-height: 170px;
    margin-bottom: 15px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.15);
}

.feature-card h3 {
    color: #8be9ff !important;
}

.feature-card p {
    color: #d8defc !important;
}

div.stButton > button {
    background: linear-gradient(
        90deg,
        #6755e8,
        #159ed0
    );
    color: white;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: bold;
    transition: 0.3s;
    width: 100%;
}

div.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #8b5cf6,
        #06b6d4
    );
    box-shadow: 0 0 20px rgba(80, 190, 255, 0.5);
    transform: translateY(-2px);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #171638,
        #102b45
    );
}

section[data-testid="stSidebar"] * {
    color: #f1f5ff !important;
}

input, textarea {
    border-radius: 10px !important;
}

div[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.06);
    padding: 15px;
    border-radius: 15px;
    border: 1px dashed #7dd3fc;
}

.result-box {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(125,211,252,0.4);
    padding: 20px;
    border-radius: 16px;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #a5b4fc;
    padding: 35px 0 10px 0;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# COMPRESSED PICKLE LOADER
# ==========================================

def load_compressed_pickle(filename):

    with open(filename, "rb") as f:
        data = f.read()

    decompressors = [
        zlib.decompress,
        gzip.decompress,
        bz2.decompress,
        lzma.decompress
    ]

    for decompress in decompressors:
        try:
            unpacked_data = decompress(data)
            return pickle.loads(unpacked_data)
        except Exception:
            continue

    # Try normal pickle if file is not compressed
    try:
        return pickle.loads(data)
    except Exception as e:
        raise ValueError(
            "Could not decode the compressed model. "
            "Please check how the model was compressed. "
            + str(e)
        )


# ==========================================
# LOAD MODELS SEPARATELY
# ==========================================

@st.cache_resource
def load_phishing_model():

    model = load_compressed_pickle(
        "phishing_detection_model_compressed.pkl"
    )

    with open("phishing_feature_columns.pkl", "rb") as f:
        columns = pickle.load(f)

    return model, columns


@st.cache_resource
def load_fake_news_model():

    with open("fake_news_detection_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("fake_news_tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


@st.cache_resource
def load_plant_model():

    model = tf.keras.models.load_model(
        "plant_disease_detection_final.keras"
    )

    return model


# ==========================================
# URL FEATURE EXTRACTION
# ==========================================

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

    obfuscated = re.findall(
        r"%[0-9a-fA-F]{2}",
        url
    )

    special_chars = sum(
        not c.isalnum()
        and c not in ":/?#[]@!$&'()*+,;=%._-"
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


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown(
    '<div class="aura-title">✦ AURA-AI ✦</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="aura-subtitle">'
    'Your Intelligent World of AI Detection'
    '</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="hero">
    <h2>Welcome to AURA-AI</h2>
    <p>
        Discover the power of Artificial Intelligence.
        Detect suspicious websites, identify fake news,
        and analyze plant diseases with intelligent AI technology.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# LOAD MODELS AND SHOW STATUS
# ==========================================

phishing_model = None
phishing_columns = None
fake_model = None
fake_vectorizer = None
plant_model = None

model_errors = {}

try:
    phishing_model, phishing_columns = load_phishing_model()
except Exception as e:
    model_errors["Phishing"] = str(e)

try:
    fake_model, fake_vectorizer = load_fake_news_model()
except Exception as e:
    model_errors["Fake News"] = str(e)

try:
    plant_model = load_plant_model()
except Exception as e:
    model_errors["Plant Disease"] = str(e)


if not model_errors:
    st.success("✨ All three AI models loaded successfully!")
else:
    for model_name, error in model_errors.items():
        st.error(f"{model_name} Model Error: {error}")


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    "<h2 style='text-align:center;'>✨ AURA-AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

choice = st.sidebar.selectbox(
    "Choose Your AI Detection System",
    [
        "Home",
        "Phishing Website Detection",
        "Fake News Detection",
        "Plant Disease Detection"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AURA-AI combines Machine Learning "
    "and Deep Learning technologies."
)


# ==========================================
# HOME PAGE
# ==========================================

if choice == "Home":

    st.header("🚀 Explore Our AI Technologies")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <h3>🌐 Phishing Detection</h3>
            <p>
                Analyze website URLs and identify
                suspicious or potentially phishing websites.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <h3>📰 Fake News Detection</h3>
            <p>
                Analyze news text and classify it
                using an AI-based machine learning model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <h3>🌱 Plant Disease Detection</h3>
            <p>
                Upload a leaf image and let AI
                predict its learned plant disease class.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.subheader("💡 How AURA-AI Works")

    st.write(
        "Choose a detection system from the sidebar, "
        "provide the required input, and let the trained "
        "AI model analyze it."
    )


# ==========================================
# PHISHING WEBSITE DETECTION
# ==========================================

elif choice == "Phishing Website Detection":

    st.header("🌐 Phishing Website Detection")

    st.write(
        "Enter a website URL to check its classification."
    )

    url = st.text_input(
        "Enter Website URL",
        placeholder="https://example.com"
    )

    if st.button("🔍 Analyze Website"):

        if not url.strip():
            st.warning("Please enter a website URL.")

        elif phishing_model is None:
            st.error(
                "Phishing model is unavailable. "
                "Please check the model loading error above."
            )

        else:
            try:
                features = extract_url_features(url)

                input_data = pd.DataFrame([features])

                input_data = input_data[phishing_columns]

                prediction = phishing_model.predict(input_data)[0]

                if str(prediction).lower() in ["1", "phishing"]:
                    st.error(
                        "⚠️ AI Prediction: Phishing Website"
                    )
                else:
                    st.success(
                        "✅ AI Prediction: Legitimate Website"
                    )

                st.caption(
                    "This is an AI classification, not a guarantee "
                    "that a website is safe."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ==========================================
# FAKE NEWS DETECTION
# ==========================================

elif choice == "Fake News Detection":

    st.header("📰 Fake News Detection")

    st.write(
        "Paste a news article or text to analyze its classification."
    )

    news = st.text_area(
        "Enter News Text",
        placeholder="Paste your news article here...",
        height=200
    )

    if st.button("🔍 Analyze News"):

        if not news.strip():
            st.warning("Please enter some news text.")

        elif fake_model is None or fake_vectorizer is None:
            st.error(
                "Fake News model is unavailable. "
                "Please check the model loading error above."
            )

        else:
            try:
                transformed = fake_vectorizer.transform([news])

                prediction = fake_model.predict(transformed)[0]

                if str(prediction).lower() in ["0", "fake"]:
                    st.error("⚠️ AI Prediction: Fake News")
                else:
                    st.success("✅ AI Prediction: Real News")

                st.caption(
                    "AI predictions can be incorrect. "
                    "Verify important news using reliable sources."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")


# ==========================================
# PLANT DISEASE DETECTION
# ==========================================

elif choice == "Plant Disease Detection":

    st.header("🌱 Plant Disease Detection")

    st.write(
        "Upload a clear image of a plant leaf."
    )

    uploaded_image = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        try:
            image = Image.open(uploaded_image).convert("RGB")

            st.image(
                image,
                caption="Uploaded Plant Image",
                width=350
            )

            if st.button("🌿 Detect Plant Disease"):

                if plant_model is None:
                    st.error(
                        "Plant model is unavailable. "
                        "Please check the model loading error above."
                    )

                else:
                    resized = image.resize((224, 224))

                    image_array = np.array(
                        resized,
                        dtype=np.float32
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    predictions = plant_model.predict(
                        image_array,
                        verbose=0
                    )

                    predicted_class = int(
                        np.argmax(predictions[0])
                    )

                    confidence = float(
                        np.max(predictions[0]) * 100
                    )

                    st.success(
                        "🌱 Prediction completed!"
                    )

                    st.metric(
                        "Predicted Class Number",
                        predicted_class
                    )

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.info(
                        "The displayed class number represents "
                        "the model's output index. A verified "
                        "class-name mapping is needed to display "
                        "the exact disease name."
                    )

        except Exception as e:
            st.error(f"Image processing error: {e}")


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div class="footer">
    ✨ AURA-AI | Intelligent Detection System
    <br>
    Powered by Machine Learning & Deep Learning
    <br>
    Educational AI Project
</div>
""", unsafe_allow_html=True)


