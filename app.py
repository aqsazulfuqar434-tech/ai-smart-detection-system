

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import zlib
import gzip
import bz2
import lzma
import re
import ipaddress
import os
from urllib.parse import urlparse
from PIL import Image
import tensorflow as tf


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="AURA-AI | Smart Detection",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# AURA-AI PREMIUM DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(ellipse at top left, #25205b 0%, transparent 45%),
        radial-gradient(ellipse at bottom right, #173d61 0%, transparent 45%),
        linear-gradient(135deg, #080d20, #11152e 55%, #101b35);
    color: #f8fafc;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3, h4 {
    color: #ffffff !important;
    font-weight: 800 !important;
}

p, label, li {
    color: #dbeafe;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10172f, #211c49);
    border-right: 1px solid rgba(103, 232, 249, 0.2);
}

[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

.aura-logo {
    text-align: center;
    font-size: 48px;
    font-weight: 900;
    letter-spacing: 3px;
    background: linear-gradient(90deg, #22d3ee, #a78bfa, #f472b6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.aura-subtitle {
    text-align: center;
    color: #cbd5e1;
    font-size: 17px;
    margin-top: 5px;
}

.hero {
    background: linear-gradient(
        120deg,
        rgba(30, 41, 90, 0.95),
        rgba(72, 35, 112, 0.85),
        rgba(14, 116, 144, 0.75)
    );
    border: 1px solid rgba(103, 232, 249, 0.35);
    border-radius: 24px;
    padding: 35px;
    text-align: center;
    box-shadow: 0 12px 40px rgba(0,0,0,0.35);
    margin: 20px 0 30px 0;
}

.hero h2 {
    font-size: 34px;
    margin-bottom: 10px;
    color: white !important;
}

.hero p {
    font-size: 16px;
    color: #e0f2fe;
}

.feature-card {
    background: linear-gradient(
        145deg,
        rgba(30, 41, 75, 0.95),
        rgba(38, 33, 80, 0.95)
    );
    border: 1px solid rgba(129, 140, 248, 0.35);
    border-radius: 20px;
    padding: 25px;
    min-height: 175px;
    margin-bottom: 12px;
    transition: 0.3s;
}

.feature-card:hover {
    border-color: #22d3ee;
    box-shadow: 0 0 22px rgba(34, 211, 238, 0.2);
}

.feature-icon {
    font-size: 35px;
}

.feature-title {
    font-size: 20px;
    font-weight: 800;
    color: #ffffff;
    margin-top: 10px;
}

.feature-description {
    color: #cbd5e1;
    font-size: 14px;
}

.section-heading {
    color: #67e8f9;
    font-size: 25px;
    font-weight: 800;
    margin-top: 25px;
    margin-bottom: 15px;
}

.stButton > button {
    width: 100%;
    border: none;
    border-radius: 12px;
    padding: 12px 18px;
    color: white;
    font-weight: 800;
    background: linear-gradient(90deg, #0891b2, #7c3aed, #db2777);
    transition: 0.25s;
}

.stButton > button:hover {
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 0 20px rgba(139, 92, 246, 0.5);
}

.stTextInput input, .stTextArea textarea {
    background-color: #17233e;
    color: white;
    border: 1px solid #38bdf8;
    border-radius: 12px;
}

[data-testid="stFileUploader"] {
    background: rgba(30, 41, 75, 0.8);
    border: 1px dashed #22d3ee;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stAlert"] {
    border-radius: 14px;
}

.result-card {
    background: linear-gradient(120deg, #172554, #312e81);
    border: 1px solid #818cf8;
    padding: 22px;
    border-radius: 16px;
    text-align: center;
    margin-top: 15px;
}

.footer {
    text-align: center;
    color: #94a3b8;
    border-top: 1px solid rgba(148,163,184,0.2);
    margin-top: 55px;
    padding-top: 20px;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# MODEL FILE LOADER
# ==========================================

def load_pickle_file(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required model file not found: {path}"
        )

    with open(path, "rb") as f:
        data = f.read()

    # Try normal pickle first
    try:
        return pickle.loads(data)
    except Exception:
        pass

    # Try compressed formats
    decompressors = [
        zlib.decompress,
        gzip.decompress,
        bz2.decompress,
        lzma.decompress
    ]

    for decompress in decompressors:
        try:
            decompressed = decompress(data)
            return pickle.loads(decompressed)
        except Exception:
            continue

    raise ValueError(
        f"Could not read model file: {path}. "
        "Please check that the correct model file was uploaded."
    )


# ==========================================
# LOAD ALL THREE AI MODELS
# ==========================================

@st.cache_resource
def load_models():

    phishing_model = load_pickle_file(
        "phishing_detection_model_compressed.pkl"
    )

    phishing_columns = load_pickle_file(
        "phishing_feature_columns.pkl"
    )

    fake_model = load_pickle_file(
        "fake_news_detection_model.pkl"
    )

    fake_vectorizer = load_pickle_file(
        "fake_news_tfidf_vectorizer.pkl"
    )

    plant_path = "plant_disease_detection_final.keras"

    if not os.path.exists(plant_path):
        raise FileNotFoundError(
            "Plant model file not found: " + plant_path
        )

    plant_model = tf.keras.models.load_model(plant_path)

    return (
        phishing_model,
        phishing_columns,
        fake_model,
        fake_vectorizer,
        plant_model
    )


# ==========================================
# PHISHING URL FEATURE EXTRACTION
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

    obfuscated = re.findall(r"%[0-9a-fA-F]{2}", url)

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
# PLANT DISEASE CLASS NAMES
# ==========================================

plant_class_names = [
    "Apple - Apple Scab",
    "Apple - Black Rot",
    "Apple - Cedar Apple Rust",
    "Apple - Healthy",
    "Blueberry - Healthy",
    "Cherry - Healthy",
    "Cherry - Powdery Mildew",
    "Corn - Cercospora Leaf Spot",
    "Corn - Common Rust",
    "Corn - Northern Leaf Blight",
    "Corn - Healthy",
    "Grape - Black Rot",
    "Grape - Esca",
    "Grape - Leaf Blight",
    "Grape - Healthy",
    "Orange - Citrus Greening",
    "Peach - Bacterial Spot",
    "Peach - Healthy",
    "Bell Pepper - Bacterial Spot",
    "Bell Pepper - Healthy",
    "Potato - Early Blight",
    "Potato - Late Blight",
    "Potato - Healthy",
    "Raspberry - Healthy",
    "Soybean - Healthy",
    "Squash - Powdery Mildew",
    "Strawberry - Leaf Scorch",
    "Strawberry - Healthy",
    "Tomato - Bacterial Spot",
    "Tomato - Early Blight",
    "Tomato - Late Blight",
    "Tomato - Leaf Mold",
    "Tomato - Septoria Leaf Spot",
    "Tomato - Spider Mites",
    "Tomato - Target Spot",
    "Tomato - Mosaic Virus",
    "Tomato - Yellow Leaf Curl Virus",
    "Tomato - Healthy"
]


# ==========================================
# WEBSITE HEADER
# ==========================================

st.markdown("""
<div class="aura-logo">✦ AURA-AI ✦</div>
<div class="aura-subtitle">
Your Intelligent World of AI Detection
</div>

<div class="hero">
    <h2>Welcome to AURA-AI</h2>
    <p>
        Discover the power of Artificial Intelligence.
        Detect suspicious websites, identify fake news,
        and analyze plant diseases with smart AI technology.
    </p>
</div>
""", unsafe_allow_html=True)


# ==========================================
# MODEL LOADING
# ==========================================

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

    st.info(
        "Please check that all five model files are uploaded "
        "in the same GitHub folder as app.py."
    )

    st.stop()


# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.markdown(
    "<h1 style='font-size:30px;text-align:center;'>✦ AURA-AI</h1>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

choice = st.sidebar.radio(
    "EXPLORE AI TOOLS",
    [
        "🏠 Home",
        "🌐 Phishing Detection",
        "📰 Fake News Detection",
        "🌱 Plant Disease Detection"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    """
    **About AURA-AI**

    A smart AI project combining
    Machine Learning and Deep Learning.

    **Powered by:**
    - Random Forest
    - Logistic Regression
    - MobileNetV2
    """
)


# ==========================================
# HOME PAGE
# ==========================================

if choice == "🏠 Home":

    st.markdown(
        '<div class="section-heading">Explore Our AI Solutions</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🌐</div>
            <div class="feature-title">Phishing Detection</div>
            <div class="feature-description">
                Analyze website URLs and identify
                potentially suspicious websites.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">📰</div>
            <div class="feature-title">Fake News Detection</div>
            <div class="feature-description">
                Analyze news text and estimate
                whether it is fake or real.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="feature-card">
            <div class="feature-icon">🌱</div>
            <div class="feature-title">Plant Disease Detection</div>
            <div class="feature-description">
                Analyze plant leaf images and
                identify possible disease categories.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">Intelligent Technology</div>',
        unsafe_allow_html=True
    )

    st.write(
        "AURA-AI brings three AI-powered detection tools "
        "together in one interactive platform."
    )

    st.info(
        "Select any AI tool from the sidebar to get started."
    )


# ==========================================
# PHISHING DETECTION
# ==========================================

elif choice == "🌐 Phishing Detection":

    st.markdown(
        '<div class="section-heading">🌐 Phishing Website Detection</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Enter a website address to let the AI model analyze "
        "its URL features."
    )

    url = st.text_input(
        "Enter website URL",
        placeholder="https://example.com"
    )

    if st.button("🔍 Analyze Website"):

        if url.strip():

            try:

                features = extract_url_features(url)

                input_data = pd.DataFrame([features])

                input_data = input_data.reindex(
                    columns=phishing_columns,
                    fill_value=0
                )

                prediction = phishing_model.predict(input_data)[0]

                if str(prediction).lower() in ["1", "phishing", "bad"]:

                    st.error(
                        "⚠️ AI Result: Potential Phishing Website"
                    )

                else:

                    st.success(
                        "✅ AI Result: Classified as Legitimate"
                    )

                st.caption(
                    "This is an AI prediction, not a guarantee "
                    "that a website is safe."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")

        else:

            st.warning("Please enter a website URL.")


# ==========================================
# FAKE NEWS DETECTION
# ==========================================

elif choice == "📰 Fake News Detection":

    st.markdown(
        '<div class="section-heading">📰 Fake News Detection</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Paste a news article or text below for AI analysis."
    )

    news = st.text_area(
        "Enter news text",
        height=220,
        placeholder="Paste your news article here..."
    )

    if st.button("🔍 Analyze News"):

        if news.strip():

            try:

                transformed = fake_vectorizer.transform([news])

                prediction = fake_model.predict(transformed)[0]

                label = str(prediction).strip().lower()

                if label in ["0", "fake", "false"]:

                    st.error("⚠️ AI Result: Fake News")

                elif label in ["fake", "false"]:

                    st.error("⚠️ AI Result: Fake News")

                else:

                    st.success("✅ AI Result: Real News")

                st.caption(
                    "AI predictions can be incorrect. "
                    "Verify important news using trusted sources."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")

        else:

            st.warning("Please enter some news text.")


# ==========================================
# PLANT DISEASE DETECTION
# ==========================================

elif choice == "🌱 Plant Disease Detection":

    st.markdown(
        '<div class="section-heading">🌱 Plant Disease Detection</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a clear plant leaf image for AI-powered analysis."
    )

    uploaded_image = st.file_uploader(
        "Upload plant leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        try:

            image = Image.open(uploaded_image).convert("RGB")

            st.image(
                image,
                caption="Your Uploaded Plant Image",
                width=400
            )

            if st.button("🔍 Detect Plant Disease"):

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

                if predicted_class < len(plant_class_names):

                    class_name = plant_class_names[predicted_class]

                else:

                    class_name = f"Class {predicted_class}"

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.success("Plant Analysis Completed!")

                st.subheader(class_name)

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.markdown("</div>", unsafe_allow_html=True)

                st.caption(
                    "This is an AI-generated estimate, not a "
                    "professional plant diagnosis."
                )

        except Exception as e:

            st.error(f"Image analysis error: {e}")


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    <p>✦ AURA-AI | Intelligent Detection Platform ✦</p>
    <p>Powered by Machine Learning & Deep Learning</p>
    <p>Educational AI Project</p>
</div>
""", unsafe_allow_html=True)

