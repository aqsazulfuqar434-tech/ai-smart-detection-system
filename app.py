import streamlit as st
import pandas as pd
import numpy as np
import pickle
import gzip
import bz2
import lzma
import zlib
import io
import joblib
import re
import ipaddress
import zipfile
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
# CUSTOM CSS - AURA-AI DESIGN
# --------------------------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background:
        radial-gradient(circle at top left, #29205b 0%, transparent 38%),
        radial-gradient(circle at bottom right, #064b68 0%, transparent 40%),
        linear-gradient(135deg, #090d22, #111a38 55%, #071c31);
    color: #ffffff;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* General text */
.stApp p,
.stApp label,
.stApp li,
.stApp span {
    color: #f3f5ff;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171936, #102b45);
    border-right: 1px solid rgba(125, 190, 255, 0.35);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #ffffff !important;
}

/* Input fields - BLACK TEXT */
.stTextInput input,
.stTextArea textarea {
    background: #ffffff !important;
    color: #111827 !important;
    border: 2px solid #9b8cff !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
}

.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #555b6e !important;
}

/* Dropdown */
[data-baseweb="select"] > div {
    background: #ffffff !important;
    border: 2px solid #9b8cff !important;
    border-radius: 10px !important;
}

[data-baseweb="select"] * {
    color: #111827 !important;
}

/* Dropdown menu */
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background: #ffffff !important;
}

[data-baseweb="menu"] * {
    color: #111827 !important;
}

/* File uploader */
[data-testid="stFileUploader"] section {
    background: #ffffff !important;
    border: 2px dashed #8b7cff !important;
    border-radius: 14px !important;
}

[data-testid="stFileUploader"] section * {
    color: #172033 !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #7565ff, #00b9d6) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.65rem 1.4rem !important;
    font-weight: 700 !important;
    transition: 0.25s ease;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #00b9d6, #7565ff) !important;
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(0, 190, 220, 0.3);
}

/* AURA heading */
.aura-title {
    text-align: center;
    font-size: 55px;
    font-weight: 900;
    letter-spacing: 5px;
    background: linear-gradient(90deg, #72c9ff, #b18aff, #f08bdc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0;
}

.aura-subtitle {
    text-align: center;
    color: #dce8ff !important;
    font-size: 18px;
    margin-top: 5px;
}

.aura-fullform {
    text-align: center;
    color: #c5caff !important;
    font-size: 13px;
    letter-spacing: 1px;
    margin-top: 5px;
}

/* Welcome card */
.welcome-card {
    background: linear-gradient(
        110deg,
        rgba(94, 55, 173, 0.45),
        rgba(0, 157, 190, 0.35)
    );
    border: 1px solid rgba(105, 210, 255, 0.5);
    border-radius: 24px;
    padding: 35px;
    text-align: center;
    margin: 30px 0;
    box-shadow: 0 10px 35px rgba(0, 0, 0, 0.18);
}

.welcome-card h2 {
    color: #ffffff !important;
    font-size: 30px;
}

.welcome-card p {
    color: #f0f5ff !important;
    font-size: 17px;
    line-height: 1.8;
}

/* Information cards */
.info-card {
    background: rgba(255, 255, 255, 0.97);
    border-radius: 17px;
    padding: 22px;
    min-height: 155px;
    border: 1px solid #b8c8ff;
    box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
}

.info-card h3 {
    color: #352b77 !important;
    font-size: 20px;
}

.info-card p {
    color: #202b42 !important;
    font-size: 15px;
}

/* Section headings */
h1, h2, h3 {
    color: #ffffff !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Divider */
hr {
    border-color: rgba(160, 190, 255, 0.35);
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# AURA-AI HEADER
# --------------------------------------------------

st.markdown("""
<div style="text-align:center;">
    <div class="aura-title">✦ AURA-AI ✦</div>
    <div class="aura-subtitle">
        Your Intelligent World of AI Detection
    </div>
    <div class="aura-fullform">
        AURA = Artificial Understanding, Recognition & Analysis
    </div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL FILE LOADER
# Supports normal pickle and compressed pickle files
# --------------------------------------------------

def load_pickle_flexible(file_name):

    file_path = Path(file_name)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Required model file not found: {file_name}"
        )

    raw_data = file_path.read_bytes()

    possible_data = [raw_data]

    # gzip
    try:
        if raw_data.startswith(b"\\x1f\\x8b"):
            possible_data.append(gzip.decompress(raw_data))
    except Exception:
        pass

    # bz2
    try:
        if raw_data.startswith(b"BZh"):
            possible_data.append(bz2.decompress(raw_data))
    except Exception:
        pass

    # xz / lzma
    try:
        if raw_data.startswith(b"\\xfd7zXZ"):
            possible_data.append(lzma.decompress(raw_data))
    except Exception:
        pass

    # zlib
    try:
        if raw_data[:1] == b"x":
            possible_data.append(zlib.decompress(raw_data))
    except Exception:
        pass

    # zip archive
    try:
        if raw_data.startswith(b"PK"):
            with zipfile.ZipFile(io.BytesIO(raw_data)) as archive:
                for name in archive.namelist():
                    if name.endswith((".pkl", ".pickle", ".joblib")):
                        possible_data.append(archive.read(name))
    except Exception:
        pass

    last_error = None

    for data in possible_data:
        try:
            return pickle.loads(data)
        except Exception as error:
            last_error = error

        try:
            return joblib.load(io.BytesIO(data))
        except Exception as error:
            last_error = error

    raise ValueError(
        f"Could not decode {file_name}. "
        f"The file may be damaged or compressed in another format. "
        f"Details: {last_error}"
    )


# --------------------------------------------------
# LOAD ALL THREE MODELS
# --------------------------------------------------

@st.cache_resource
def load_models():

    phishing_model = load_pickle_flexible(
        "phishing_detection_model_compressed.pkl"
    )

    phishing_columns = load_pickle_flexible(
        "phishing_feature_columns.pkl"
    )

    fake_model = load_pickle_flexible(
        "fake_news_detection_model.pkl"
    )

    fake_vectorizer = load_pickle_flexible(
        "fake_news_tfidf_vectorizer.pkl"
    )

    plant_model = tf.keras.models.load_model(
        "plant_disease_detection_final.keras",
        compile=False
    )

    return (
        phishing_model,
        phishing_columns,
        fake_model,
        fake_vectorizer,
        plant_model
    )


# --------------------------------------------------
# URL FEATURE EXTRACTION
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


# --------------------------------------------------
# PLANT DISEASE CLASS NAMES
# --------------------------------------------------

plant_class_names = [
    "Apple - Apple Scab",
    "Apple - Black Rot",
    "Apple - Cedar Apple Rust",
    "Apple - Healthy",
    "Blueberry - Healthy",
    "Cherry - Healthy",
    "Cherry - Powdery Mildew",
    "Corn - Cercospora Leaf Spot / Gray Leaf Spot",
    "Corn - Common Rust",
    "Corn - Northern Leaf Blight",
    "Corn - Healthy",
    "Grape - Black Rot",
    "Grape - Esca / Black Measles",
    "Grape - Leaf Blight",
    "Grape - Healthy",
    "Orange - Huanglongbing / Citrus Greening",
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
    "Tomato - Yellow Leaf Curl Virus",
    "Tomato - Mosaic Virus",
    "Tomato - Healthy"
]


# --------------------------------------------------
# WELCOME SECTION
# --------------------------------------------------

st.markdown("""
<div class="welcome-card">
    <h2>Welcome to AURA-AI</h2>
    <p>
        Discover the power of Artificial Intelligence.
        Detect suspicious websites, identify fake news,
        and analyze plant diseases with intelligent AI technology.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.markdown(
    "<h2 style='text-align:center;'>✨ AURA-AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.markdown("---")

st.sidebar.markdown("### Choose Your AI Detection System")

choice = st.sidebar.selectbox(
    "Select a system:",
    [
        "Home",
        "Phishing Website Detection",
        "Fake News Detection",
        "Plant Disease Detection"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div class="info-card">
    <h3>About AURA-AI</h3>
    <p>
        A smart AI project that uses Machine Learning
        and Deep Learning to support digital safety,
        information checking, and plant health analysis.
    </p>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown("""
<p style="text-align:center; font-size:12px;">
    Developed as an AI-based academic project<br>
    © AURA-AI
</p>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

try:

    (
        phishing_model,
        phishing_columns,
        fake_model,
        fake_vectorizer,
        plant_model
    ) = load_models()

    models_loaded = True

except Exception as error:

    models_loaded = False

    st.error(f"Model loading error: {error}")

    st.warning(
        "Please check that all five model files are uploaded "
        "in the same GitHub folder as app.py."
    )


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if choice == "Home":

    st.markdown("## Explore Our AI Systems")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🌐 Phishing Detection</h3>
            <p>
                Analyze website URL features and identify
                potentially suspicious websites.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>📰 Fake News Detection</h3>
            <p>
                Analyze news text using Natural Language
                Processing and Machine Learning.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h3>🌱 Plant Disease Detection</h3>
            <p>
                Analyze a plant leaf image and predict
                its possible disease category.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.info(
        "Choose any AI detection system from the sidebar "
        "to get started."
    )


# --------------------------------------------------
# PHISHING WEBSITE DETECTION
# --------------------------------------------------

elif choice == "Phishing Website Detection":

    st.header("🌐 Phishing Website Detection")

    st.write(
        "Enter a website URL to analyze its extracted features."
    )

    if models_loaded:

        url = st.text_input(
            "Enter Website URL",
            placeholder="Example: https://example.com"
        )

        if st.button("🔍 Check Website"):

            if url.strip():

                try:

                    features = extract_url_features(url)

                    input_data = pd.DataFrame([features])

                    input_data = input_data.reindex(
                        columns=list(phishing_columns),
                        fill_value=0
                    )

                    prediction = phishing_model.predict(input_data)[0]

                    if str(prediction).lower() in [
                        "1", "phishing", "bad", "malicious"
                    ]:

                        st.error(
                            "⚠️ Warning: This website is classified "
                            "as Phishing!"
                        )

                    else:

                        st.success(
                            "✅ This website is classified as Legitimate."
                        )

                    st.caption(
                        "This is an AI model prediction, not a guarantee "
                        "that a website is safe."
                    )

                except Exception as error:

                    st.error(f"Prediction error: {error}")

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

    if models_loaded:

        news = st.text_area(
            "Enter News Text",
            placeholder="Paste your news text here...",
            height=200
        )

        if st.button("🔍 Analyze News"):

            if news.strip():

                try:

                    transformed = fake_vectorizer.transform([news])

                    prediction = fake_model.predict(transformed)[0]

                    predicted_text = str(prediction).strip().lower()

                    if predicted_text in ["0", "fake", "false"]:

                        st.error("⚠️ Prediction: Fake News")

                    elif predicted_text in ["1", "real", "true"]:

                        st.success("✅ Prediction: Real News")

                    else:

                        st.info(
                            f"Model prediction: {prediction}"
                        )

                    st.caption(
                        "AI predictions can be incorrect. "
                        "Verify important news with reliable sources."
                    )

                except Exception as error:

                    st.error(f"Prediction error: {error}")

            else:

                st.warning("Please enter some news text.")


# --------------------------------------------------
# PLANT DISEASE DETECTION
# --------------------------------------------------

elif choice == "Plant Disease Detection":

    st.header("🌱 Plant Disease Detection")

    st.write(
        "Upload a clear image of a plant leaf for AI analysis."
    )

    if models_loaded:

        uploaded_image = st.file_uploader(
            "Upload Plant Leaf Image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_image is not None:

            try:

                image = Image.open(uploaded_image).convert("RGB")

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

                    if predicted_class < len(plant_class_names):

                        predicted_name = plant_class_names[
                            predicted_class
                        ]

                    else:

                        predicted_name = (
                            f"Class {predicted_class}"
                        )

                    st.success(
                        f"🌱 Predicted Result: {predicted_name}"
                    )

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    st.caption(
                        "This is an AI prediction, not a professional "
                        "plant diagnosis."
                    )

            except Exception as error:

                st.error(f"Image prediction error: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px;">
    <p style="color:#d6ddff;">
        ✨ AURA-AI | Artificial Understanding,
        Recognition & Analysis
    </p>
    <p style="color:#aebce0; font-size:13px;">
        Intelligent Detection • Smart Technology • AI Innovation
    </p>
</div>
""", unsafe_allow_html=True)
