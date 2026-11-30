
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import ipaddress
import gzip
import zlib
import bz2
import lzma
import joblib

from pathlib import Path
from urllib.parse import urlparse
from PIL import Image
import tensorflow as tf


# --------------------------------------------------
# PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="AURA-AI | Smart Detection",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# AURA-AI CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background:
        radial-gradient(circle at top left, #242052 0%, transparent 35%),
        linear-gradient(120deg, #090e25 0%, #111a38 50%, #063b50 100%);
    color: #ffffff;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* General headings */
h1, h2, h3, h4 {
    color: #f5f5ff !important;
    font-weight: 750 !important;
}

/* Normal text */
.stApp p,
.stApp label,
.stApp li {
    color: #f1f3ff;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #151b39 0%,
        #102b45 100%
    );
    border-right: 1px solid #6875a8;
}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {
    color: #ffffff !important;
}

/* Sidebar information card */
.sidebar-card {
    background: linear-gradient(135deg, #e6e1ff, #c9f3f3);
    color: #111a35 !important;
    padding: 22px;
    border-radius: 18px;
    line-height: 1.8;
    margin-top: 25px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.2);
}

.sidebar-card * {
    color: #111a35 !important;
}

/* AURA heading */
.aura-title {
    text-align: center;
    font-size: 65px;
    font-weight: 900;
    letter-spacing: 5px;
    background: linear-gradient(
        90deg,
        #73b9ff,
        #b28aff,
        #e58bdb
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.aura-subtitle {
    text-align: center;
    color: #e4eaff !important;
    font-size: 19px;
    margin-top: 8px;
}

.aura-full-form {
    text-align: center;
    color: #c9d6ff !important;
    font-size: 14px;
    letter-spacing: 1.3px;
    margin-bottom: 30px;
}

/* Welcome panel */
.welcome-card {
    background: linear-gradient(
        115deg,
        rgba(91, 59, 174, 0.65),
        rgba(0, 151, 177, 0.48)
    );
    border: 1px solid rgba(105, 210, 255, 0.45);
    border-radius: 25px;
    padding: 38px 28px;
    text-align: center;
    margin: 25px 0 35px 0;
    box-shadow: 0 12px 35px rgba(0,0,0,0.18);
}

.welcome-card h2 {
    color: #ffffff !important;
    font-size: 32px;
}

.welcome-card p {
    color: #f5f7ff !important;
    font-size: 17px;
    line-height: 1.8;
}

/* Feature cards */
.feature-card {
    background: linear-gradient(
        135deg,
        #e9e4ff,
        #d3f2f4
    );
    border: 1px solid #a6c9e9;
    border-radius: 20px;
    padding: 25px;
    min-height: 190px;
    box-shadow: 0 8px 22px rgba(0,0,0,0.15);
    transition: 0.3s ease;
}

.feature-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 12px 28px rgba(0,0,0,0.25);
}

.feature-card h3 {
    color: #172044 !important;
    font-size: 21px;
}

.feature-card p {
    color: #18213d !important;
    font-size: 15px;
    line-height: 1.7;
}

/* Input boxes */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] div {
    color: #111827 !important;
    background-color: #f5f6ff !important;
    border-radius: 10px !important;
    font-size: 16px !important;
}

.stTextInput label,
.stTextArea label,
.stFileUploader label {
    color: #ffffff !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: linear-gradient(135deg, #e9e4ff, #d3f2f4);
    padding: 15px;
    border-radius: 15px;
}

[data-testid="stFileUploader"] * {
    color: #172044 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        100deg,
        #7958ef,
        #00b8d4
    );
    color: #ffffff !important;
    border: none;
    border-radius: 12px;
    padding: 12px 25px;
    font-weight: 700;
    font-size: 16px;
    transition: 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 20px rgba(0,190,220,0.3);
    border: 1px solid #a8f1ff;
}

/* Result boxes */
.result-card {
    background: linear-gradient(
        120deg,
        #e9e5ff,
        #d9f5f1
    );
    border: 1px solid #9bc8e6;
    border-radius: 17px;
    padding: 22px;
    margin: 18px 0;
    box-shadow: 0 7px 20px rgba(0,0,0,0.18);
}

.result-card h3,
.result-card p,
.result-card strong,
.result-card span {
    color: #111827 !important;
}

/* Streamlit success, warning and error messages */
[data-testid="stAlert"] {
    background-color: #edf2ff !important;
    border-radius: 13px !important;
}

[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #111827 !important;
}

/* Metric */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #e9e4ff, #d3f2f4);
    padding: 18px;
    border-radius: 15px;
}

[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #111827 !important;
}

/* Horizontal line */
hr {
    border-color: rgba(190, 205, 255, 0.4);
}

/* Footer */
.aura-footer {
    text-align: center;
    color: #cbd5f5 !important;
    padding: 25px 0 5px 0;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD COMPRESSED OR NORMAL PICKLE FILE
# --------------------------------------------------

def load_pickle_file(filename):

    path = Path(filename)

    if not path.exists():
        raise FileNotFoundError(
            f"File not found: {filename}"
        )

    # First try joblib
    try:
        return joblib.load(filename)
    except Exception:
        pass

    raw_data = path.read_bytes()

    # Try normal pickle
    try:
        return pickle.loads(raw_data)
    except Exception:
        pass

    # Try common compression formats
    decompress_methods = [
        gzip.decompress,
        zlib.decompress,
        bz2.decompress,
        lzma.decompress
    ]

    for method in decompress_methods:
        try:
            decompressed = method(raw_data)
            return pickle.loads(decompressed)
        except Exception:
            continue

    raise ValueError(
        f"Could not decode {filename}. "
        "Please check its original compression format."
    )


# --------------------------------------------------
# LOAD ALL THREE MODELS
# --------------------------------------------------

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


# --------------------------------------------------
# PHISHING FEATURE EXTRACTION
# --------------------------------------------------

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


# --------------------------------------------------
# HEADER
# --------------------------------------------------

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

st.markdown(
    '<div class="aura-full-form">'
    'AURA = Artificial Understanding, Recognition & Analysis'
    '</div>',
    unsafe_allow_html=True
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown(
    """
    <h2 style="text-align:center; color:#ffffff;">
        ✨ AURA-AI
    </h2>
    <hr>
    """,
    unsafe_allow_html=True
)

st.sidebar.subheader("Choose Your AI Detection System")

choice = st.sidebar.selectbox(
    "Select a system:",
    [
        "Home",
        "Phishing Website Detection",
        "Fake News Detection",
        "Plant Disease Detection"
    ]
)

st.sidebar.markdown(
    """
    <hr>
    <div class="sidebar-card">
        <h3>About AURA-AI</h3>
        A smart AI project that uses Machine Learning
        and Deep Learning to support digital safety,
        information checking, and plant health analysis.
        <br><br>
        <strong>Our Mission:</strong>
        Making AI technology useful, understandable,
        and accessible.
    </div>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# WELCOME PAGE
# --------------------------------------------------

if choice == "Home":

    st.markdown(
        """
        <div class="welcome-card">
            <h2>Welcome to AURA-AI</h2>
            <p>
                Discover the power of Artificial Intelligence.
                Detect suspicious websites, identify potentially
                fake news, and analyze plant diseases with
                intelligent AI technology.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.header("Explore Our AI Systems")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🌐 Phishing Detection</h3>
                <p>
                    Analyze website URL features and identify
                    potentially suspicious websites.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📰 Fake News Detection</h3>
                <p>
                    Analyze news text using Natural Language
                    Processing and Machine Learning.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🌱 Plant Disease Detection</h3>
                <p>
                    Analyze a plant leaf image and predict
                    its possible disease category.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )


# --------------------------------------------------
# LOAD MODELS FOR DETECTION PAGES
# --------------------------------------------------

if choice != "Home":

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
            "Please check that all five model files "
            "are uploaded in the same GitHub folder as app.py."
        )

        st.stop()


# --------------------------------------------------
# PHISHING WEBSITE DETECTION
# --------------------------------------------------

if choice == "Phishing Website Detection":

    st.header("🌐 Phishing Website Detection")

    st.write(
        "Enter a website URL to analyze its extracted features."
    )

    url = st.text_input(
        "Enter Website URL",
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

                prediction = phishing_model.predict(
                    input_data
                )[0]

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                if str(prediction).lower() in ["1", "phishing"]:
                    st.error(
                        "⚠️ Warning: This website is classified as Phishing!"
                    )
                else:
                    st.success(
                        "✅ This website is classified as Legitimate."
                    )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "AI predictions can be incorrect. "
                    "Do not enter passwords or sensitive information "
                    "on suspicious websites."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")

        else:
            st.warning("Please enter a website URL.")


# --------------------------------------------------
# FAKE NEWS DETECTION
# --------------------------------------------------

elif choice == "Fake News Detection":

    st.header("📰 Fake News Detection")

    st.write(
        "Paste a news article or news paragraph below."
    )

    news = st.text_area(
        "Enter News Text",
        placeholder="Paste your news article here...",
        height=220
    )

    if st.button("🔍 Analyze News"):

        if news.strip():

            try:
                transformed = fake_vectorizer.transform(
                    [news]
                )

                prediction = fake_model.predict(
                    transformed
                )[0]

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                if str(prediction).lower() in ["0", "fake"]:
                    st.error("⚠️ Prediction: Fake News")
                else:
                    st.success("✅ Prediction: Real News")

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "AI predictions can be incorrect. "
                    "Verify important news with reliable sources."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")

        else:
            st.warning("Please enter some news text.")


# --------------------------------------------------
# PLANT DISEASE DETECTION
# --------------------------------------------------

elif choice == "Plant Disease Detection":

    st.header("🌱 Plant Disease Detection")

    st.write(
        "Upload a clear image of a plant leaf to analyze it."
    )

    uploaded_image = st.file_uploader(
        "Upload Plant Leaf Image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_image is not None:

        try:
            image = Image.open(
                uploaded_image
            ).convert("RGB")

            st.image(
                image,
                caption="Uploaded Plant Leaf",
                use_container_width=True
            )

            if st.button("🌿 Detect Plant Disease"):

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

                st.markdown(
                    '<div class="result-card">',
                    unsafe_allow_html=True
                )

                st.subheader("🌱 Detection Result")

                st.write(
                    f"Predicted Class Number: {predicted_class}"
                )

                st.metric(
                    "Model Confidence",
                    f"{confidence:.2f}%"
                )

                st.markdown(
                    '</div>',
                    unsafe_allow_html=True
                )

                st.info(
                    "This is an AI prediction, not a professional "
                    "plant diagnosis."
                )

        except Exception as e:
            st.error(f"Image prediction error: {e}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="aura-footer">
        ✨ AURA-AI | Artificial Understanding,
        Recognition & Analysis
        <br>
        Powered by Machine Learning and Deep Learning
    </div>
    """,
    unsafe_allow_html=True
)
