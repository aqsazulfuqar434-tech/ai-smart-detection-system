import streamlit as st
import pandas as pd
import numpy as np
import pickle, re, ipaddress, gzip, zlib, bz2, lzma, joblib, html
from pathlib import Path
from urllib.parse import urlparse
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="AURA-AI | Smart Detection", page_icon="✨",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------- THEME ----------------------
st.markdown("""
<style>
.stApp {
 background: radial-gradient(circle at 12% 5%,rgba(91,68,170,.25),transparent 28%),
 linear-gradient(125deg,#090f29 0%,#111b3b 52%,#063b50 100%);
 color:#f4f6ff;
}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"] {
 background:transparent !important;
}
.block-container {padding-top:1.5rem!important;max-width:1320px;padding-bottom:3rem!important}
h1,h2,h3,h4 {color:#f5f6ff!important;font-weight:800!important}
p,li,label {color:#eef2ff}
section[data-testid="stSidebar"] {
 background:linear-gradient(180deg,#151b39,#102b45);
 border-right:1px solid rgba(160,180,255,.38);
}
section[data-testid="stSidebar"] * {color:#f7f8ff}
.sidebar-card {
 background:linear-gradient(140deg,rgba(91,71,163,.42),rgba(0,145,164,.25));
 border:1px solid rgba(145,190,255,.38);border-radius:18px;padding:19px;
 line-height:1.75;margin-top:20px;color:#f5f7ff!important
}
.aura-title {
 text-align:center;font-size:clamp(38px,5vw,62px);font-weight:950;letter-spacing:4px;
 background:linear-gradient(90deg,#75c4ff,#b28aff,#ed8bdc);
 -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0
}
.aura-subtitle{text-align:center;color:#e4eaff!important;font-size:18px;margin-top:5px}
.aura-full-form{text-align:center;color:#cbd8ff!important;font-size:13px;
 letter-spacing:1px;margin:4px 0 25px}
.welcome-card {
 background:linear-gradient(115deg,rgba(91,59,174,.55),rgba(0,151,177,.35));
 border:1px solid rgba(105,210,255,.48);border-radius:24px;padding:32px 26px;
 text-align:center;margin:22px 0 34px;box-shadow:0 12px 32px rgba(0,0,0,.18)
}
.welcome-card h2{color:#fff!important}.welcome-card p{color:#f4f6ff!important;line-height:1.8}
.feature-card {
 background:linear-gradient(145deg,rgba(74,67,145,.48),rgba(0,111,132,.34));
 border:1px solid rgba(132,195,255,.42);border-radius:19px;padding:22px;min-height:180px;
 box-shadow:0 8px 22px rgba(0,0,0,.16)
}
.feature-card h3{color:#fff!important}.feature-card p{color:#e9efff!important;line-height:1.7}
.stTextInput input,.stTextArea textarea,[data-baseweb="select"]>div {
 color:#111827!important;background:#f3f5ff!important;border:1px solid #aab8df!important;
 border-radius:11px!important;font-size:16px!important
}
.stTextInput input::placeholder,.stTextArea textarea::placeholder{color:#667085!important}
.stTextInput label,.stTextArea label,.stFileUploader label{color:#f5f6ff!important;font-weight:650!important}
[data-testid="stFileUploader"] {
 background:linear-gradient(135deg,rgba(116,94,190,.28),rgba(0,145,164,.22));
 border:1px solid rgba(145,190,255,.42);border-radius:15px;padding:14px
}
[data-testid="stFileUploader"] *{color:#f5f6ff!important}
.stButton>button {
 background:linear-gradient(100deg,#7958ef,#00b8d4)!important;color:#fff!important;
 border:0!important;border-radius:12px!important;padding:11px 24px!important;
 font-weight:750!important;font-size:16px!important;min-height:46px
}
.stButton>button:hover{box-shadow:0 6px 20px rgba(0,190,220,.3);border:1px solid #a8f1ff!important}
.result-card {
 background:linear-gradient(120deg,#e9e5ff 0%,#d7f2f0 100%);
 border:1px solid #9bc8e6;border-radius:18px;padding:23px 25px;margin:17px 0;
 box-shadow:0 7px 20px rgba(0,0,0,.16);color:#111827!important
}
.result-card h2,.result-card h3,.result-card h4,.result-card p,.result-card li,
.result-card strong,.result-card span{color:#111827!important}
.result-card .status{font-size:23px;font-weight:850;margin-bottom:9px;color:#111827!important}
.result-card p,.result-card li{line-height:1.65}
.result-card li{margin-bottom:5px}
[data-testid="stAlert"]{border-radius:13px!important}
[data-testid="stAlert"] p,[data-testid="stAlert"] span{color:#111827!important}
[data-testid="stMetric"] {
 background:linear-gradient(135deg,#e9e4ff,#d3f2f4);border:1px solid #a6c9e9;
 padding:16px;border-radius:15px
}
[data-testid="stMetric"] label,[data-testid="stMetricValue"]{color:#111827!important}
hr{border-color:rgba(190,205,255,.35)!important}
.footer{text-align:center;color:#cbd5f5!important;padding:28px 0 5px;font-size:13px}

/* Readable sidebar system selector: keep its label white, selected value dark. */
section[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"],
section[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input {
 color:#111827!important;
}

/* Readable plant image uploader and uploaded filename. */
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] *,
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] * {
 color:#111827!important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button {
 color:#ffffff!important;
}

/* High-contrast model confidence panel. */
.confidence-card {
 background:linear-gradient(120deg,#e9e5ff 0%,#d7f2f0 100%);
 border:1px solid #9bc8e6;border-radius:16px;padding:17px 21px;
 margin:14px 0 8px;box-shadow:0 6px 16px rgba(0,0,0,.14);
}
.confidence-card .confidence-label {
 color:#24324a!important;font-size:15px;font-weight:750;margin-bottom:5px;
}
.confidence-card .confidence-value {
 color:#111827!important;font-size:32px;font-weight:850;line-height:1.2;
}
</style>
""", unsafe_allow_html=True)


# ---------------------- MODEL FILES ----------------------
def load_pickle_file(filename):
    path = Path(filename)
    if not path.exists():
        raise FileNotFoundError(f"Required model file not found: {filename}")
    try:
        return joblib.load(path)
    except Exception:
        pass
    raw = path.read_bytes()
    try:
        return pickle.loads(raw)
    except Exception:
        pass
    for decompress in (gzip.decompress, zlib.decompress, bz2.decompress, lzma.decompress):
        try:
            return pickle.loads(decompress(raw))
        except Exception:
            continue
    raise ValueError(f"Could not decode {filename}. Check the uploaded model file.")

@st.cache_resource
def load_models():
    phishing_model = load_pickle_file("phishing_detection_model_compressed.pkl")
    phishing_columns = load_pickle_file("phishing_feature_columns.pkl")
    fake_model = load_pickle_file("fake_news_detection_model.pkl")
    fake_vectorizer = load_pickle_file("fake_news_tfidf_vectorizer.pkl")
    plant_model = tf.keras.models.load_model("plant_disease_detection_final.keras")
    return phishing_model, phishing_columns, fake_model, fake_vectorizer, plant_model

def show_result(title, status, explanation, actions, note=None):
    items = "".join(f"<li>{html.escape(str(x))}</li>" for x in actions)
    note_html = f"<p><b>Note:</b> {html.escape(str(note))}</p>" if note else ""
    st.markdown(f"""
    <div class="result-card">
      <div class="status">{html.escape(title)}</div>
      <h3>{html.escape(status)}</h3>
      <p>{html.escape(explanation)}</p>
      <h4>What you can do</h4><ul>{items}</ul>{note_html}
    </div>""", unsafe_allow_html=True)

def show_confidence(confidence):
    """Display model confidence with strong contrast on the AURA-AI theme."""
    st.markdown(f'''
    <div class="confidence-card">
      <div class="confidence-label">Model confidence</div>
      <div class="confidence-value">{float(confidence):.2f}%</div>
    </div>
    ''', unsafe_allow_html=True)


def get_confidence(model, data, prediction):
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(data)[0]
            classes = list(getattr(model, "classes_", range(len(probs))))
            return float(probs[classes.index(prediction)] * 100) if prediction in classes else float(max(probs)*100)
        except Exception:
            return None
    return None

def extract_url_features(url):
    url = str(url).strip()
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    parsed = urlparse(url)
    domain = parsed.netloc.split("@")[-1].split(":")[0].lower()
    try:
        ipaddress.ip_address(domain); is_ip = 1
    except ValueError:
        is_ip = 0
    parts = domain.split(".")
    tld = parts[-1] if parts else ""
    length = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)
    encoded = re.findall(r"%[0-9a-fA-F]{2}", url)
    special = sum(not c.isalnum() and c not in ":/?#[]@!$&'()*+,;=%._-" for c in url)
    data = {
        "URLLength":length,"DomainLength":len(domain),"IsDomainIP":is_ip,
        "TLDLength":len(tld),"NoOfSubDomain":max(len(parts)-2,0),
        "HasObfuscation":int(bool(encoded)),"NoOfObfuscatedChar":len(encoded),
        "ObfuscationRatio":len(encoded)/max(length,1),"NoOfLettersInURL":letters,
        "LetterRatioInURL":letters/max(length,1),"NoOfDegitsInURL":digits,
        "DegitRatioInURL":digits/max(length,1),"NoOfEqualsInURL":url.count("="),
        "NoOfQMarkInURL":url.count("?"),"NoOfAmpersandInURL":url.count("&"),
        "NoOfOtherSpecialCharsInURL":special,"SpacialCharRatioInURL":special/max(length,1),
        "IsHTTPS":int(parsed.scheme=="https")
    }
    return data, domain

# Standard 38 PlantVillage labels, in the usual alphabetical TFDS label order.
PLANT_LABELS = [
"Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust","Apple___healthy",
"Blueberry___healthy","Cherry_(including_sour)___Powdery_mildew","Cherry_(including_sour)___healthy",
"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot","Corn_(maize)___Common_rust",
"Corn_(maize)___Northern_Leaf_Blight","Corn_(maize)___healthy","Grape___Black_rot",
"Grape___Esca_(Black_Measles)","Grape___Leaf_blight_(Isariopsis_Leaf_Spot)","Grape___healthy",
"Orange___Haunglongbing_(Citrus_greening)","Peach___Bacterial_spot","Peach___healthy",
"Pepper,_bell___Bacterial_spot","Pepper,_bell___healthy","Potato___Early_blight",
"Potato___Late_blight","Potato___healthy","Raspberry___healthy","Soybean___healthy",
"Squash___Powdery_mildew","Strawberry___Leaf_scorch","Strawberry___healthy",
"Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight","Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot","Tomato___Spider_mites Two-spotted_spider_mite",
"Tomato___Target_Spot","Tomato___Tomato_Yellow_Leaf_Curl_Virus",
"Tomato___Tomato_mosaic_virus","Tomato___healthy"]

def plant_guidance(label):
    low = label.lower()
    if "healthy" in low:
        return ("The model classifies this leaf as healthy. This does not guarantee the entire plant is disease-free.",
                ["Continue normal plant care and suitable watering.",
                 "Inspect leaves regularly for new spots, yellowing, or wilting.",
                 "Avoid overwatering and provide suitable light."])
    if any(x in low for x in ["virus","mosaic","yellow_leaf_curl"]):
        return ("This class is associated with a viral plant disease. Symptoms can include leaf curling, mottling, yellowing, or stunted growth.",
                ["Separate the affected plant from healthy plants if practical.",
                 "Check for insects such as whiteflies or aphids.",
                 "Clean tools and avoid taking cuttings from a suspected infected plant.",
                 "Ask a local agriculture expert; many plant viruses have no direct cure."])
    if "bacterial" in low:
        return ("This class is associated with a bacterial leaf disease, which may cause spots or lesions.",
                ["Avoid overhead watering and keep leaves dry where possible.",
                 "Remove badly affected leaves with clean tools if appropriate.",
                 "Clean tools and avoid moving wet plant material between plants.",
                 "Confirm the diagnosis locally before applying a treatment."])
    if any(x in low for x in ["rust","mildew","scab","blight","rot","leaf_spot","esca","scorch","target_spot"]):
        return ("This class is associated with a fungal or fungus-like leaf disease. It may cause spots, patches, powdery growth, or leaf damage.",
                ["Remove fallen and severely affected leaves where practical.",
                 "Water near the soil instead of wetting the leaves.",
                 "Improve spacing and airflow around plants.",
                 "Confirm the disease with a local specialist before using a fungicide."])
    return ("The model has identified a possible plant disease category. Similar-looking symptoms and image quality can affect the prediction.",
            ["Take a clear photo in natural light.",
             "Check other leaves and stems for similar symptoms.",
             "Avoid applying chemicals until the diagnosis is confirmed.",
             "Consult a local gardening or agricultural specialist if symptoms spread."])


# ---------------------- PAGE HEADER ----------------------
st.markdown('<div class="aura-title">✦ AURA-AI ✦</div>', unsafe_allow_html=True)
st.markdown('<div class="aura-subtitle">Your Intelligent World of AI Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="aura-full-form">AURA = Artificial Understanding, Recognition &amp; Analysis</div>', unsafe_allow_html=True)

st.sidebar.markdown('<h2 style="text-align:center">✨ AURA-AI</h2><hr>', unsafe_allow_html=True)
st.sidebar.subheader("Choose Your AI Detection System")
choice = st.sidebar.selectbox("Select a system:", [
    "Home","Phishing Website Detection","Fake News Detection","Plant Disease Detection"])
st.sidebar.markdown("""
<hr><div class="sidebar-card">
<h3>About AURA-AI</h3>
A smart AI project using Machine Learning and Deep Learning to support digital
safety, information checking, and plant health analysis.<br><br>
<b>Our Mission</b><br>Making AI technology useful, understandable, and accessible.
</div>""", unsafe_allow_html=True)


# ---------------------- HOME ----------------------
if choice == "Home":
    st.markdown("""
    <div class="welcome-card"><h2>Welcome to AURA-AI</h2>
    <p>Discover the power of Artificial Intelligence. Check suspicious website links,
    examine news text, and analyze plant leaf images with machine learning and deep learning.</p></div>
    """, unsafe_allow_html=True)
    st.header("Explore Our AI Systems")
    a,b,c = st.columns(3)
    with a:
        st.markdown('<div class="feature-card"><h3>🌐 Phishing Detection</h3><p>Examine URL characteristics and flag links that may be suspicious.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="feature-card"><h3>📰 Fake News Detection</h3><p>Use NLP and machine learning to classify writing patterns in news text.</p></div>', unsafe_allow_html=True)
    with c:
        st.markdown('<div class="feature-card"><h3>🌱 Plant Disease Detection</h3><p>Analyze a leaf image and display the predicted PlantVillage class and care guidance.</p></div>', unsafe_allow_html=True)
    st.caption("These educational AI models make predictions; they do not provide guarantees or professional diagnoses.")


# ---------------------- LOAD MODELS ----------------------
if choice != "Home":
    try:
        phishing_model, phishing_columns, fake_model, fake_vectorizer, plant_model = load_models()
        st.success("All three AI models loaded successfully!")
    except Exception as e:
        st.error(f"Model loading error: {e}")
        st.info("Required files beside app.py: phishing_detection_model_compressed.pkl, "
                "phishing_feature_columns.pkl, fake_news_detection_model.pkl, "
                "fake_news_tfidf_vectorizer.pkl, plant_disease_detection_final.keras.")
        st.stop()


# ---------------------- PHISHING PAGE ----------------------
if choice == "Phishing Website Detection":
    st.header("🌐 Phishing Website Detection")
    st.write("Enter a website URL to examine some of its technical characteristics.")
    url = st.text_input("Enter Website URL", placeholder="https://example.com")
    if st.button("🔍 Analyze Website"):
        if not url.strip():
            st.warning("Please enter a website URL.")
        else:
            try:
                features, domain = extract_url_features(url)
                if not domain or "." not in domain:
                    st.error("Please enter a valid domain, such as example.com.")
                    st.stop()
                X = pd.DataFrame([features]).reindex(columns=list(phishing_columns), fill_value=0)
                pred = phishing_model.predict(X)[0]
                confidence = get_confidence(phishing_model, X, pred)
                phishing = str(pred).strip().lower() in ("1","phishing","true","yes")
                signs = []
                if not features["IsHTTPS"]: signs.append("The link uses HTTP rather than HTTPS.")
                if features["IsDomainIP"]: signs.append("The host is an IP address rather than a usual domain.")
                if features["URLLength"] > 75: signs.append("The URL is unusually long.")
                if features["NoOfSubDomain"] >= 3: signs.append("The URL contains several subdomains.")
                if features["HasObfuscation"]: signs.append("The URL contains encoded characters.")
                if not signs: signs.append("The simple URL checks did not find the warning signs listed above.")
                if phishing:
                    show_result("🌐 Website Analysis Result","⚠️ Potentially Phishing",
                        f"The trained model classified {domain} as potentially phishing. This is a warning, not proof that the website is malicious.",
                        ["Do not enter passwords, banking details, or one-time codes.",
                         "Open the organisation's official website by typing its known address yourself.",
                         "Check the domain spelling and verify the link through an independent trusted source.",
                         "Ask your school, workplace, or IT support team if you are unsure."],
                        "URL indicators: " + " ".join(signs))
                else:
                    show_result("🌐 Website Analysis Result","✅ Likely Legitimate",
                        f"The trained model classified {domain} as likely legitimate. This does not guarantee that the website is safe or uncompromised.",
                        ["Check that the domain is exactly the one you intended to visit.",
                         "Do not share passwords or payment details through unexpected links.",
                         "Confirm important links through the organisation's official website."],
                        "URL indicators: " + " ".join(signs))
                if confidence is not None: show_confidence(confidence)
                st.caption("This model examines a limited set of URL features. It does not visit the site or inspect its page content. Predictions can be wrong.")
            except Exception as e:
                st.error(f"Prediction error: {e}")


# ---------------------- FAKE NEWS PAGE ----------------------
elif choice == "Fake News Detection":
    st.header("📰 Fake News Detection")
    st.write("Paste a news paragraph or article text below.")
    news = st.text_area("Enter News Text",placeholder="Paste your news article here...",height=220)
    if st.button("🔍 Analyze News"):
        if not news.strip():
            st.warning("Please enter some news text.")
        else:
            try:
                vector = fake_vectorizer.transform([news])
                pred = fake_model.predict(vector)[0]
                confidence = get_confidence(fake_model,vector,pred)
                fake = str(pred).strip().lower() in ("0","fake","false")
                if fake:
                    show_result("📰 News Text Analysis","⚠️ Fake-news pattern predicted",
                        "The text is more similar to fake-news examples learned during training. This does not establish that the story is false.",
                        ["Search the exact headline and key claims in multiple reliable news sources.",
                         "Check the publication date, author, and original source.",
                         "Look for an official statement or primary document supporting the claim.",
                         "Do not forward it as confirmed until its main claims are independently verified."],
                        "Why this result? The model uses learned word and phrase patterns. It does not independently check live events or facts.")
                else:
                    show_result("📰 News Text Analysis","✅ Real-news pattern predicted",
                        "The text is more similar to real-news examples learned during training. This is not proof that every statement is accurate.",
                        ["Compare the event with multiple established news organisations.",
                         "Verify names, dates, numbers, and quotations against original sources.",
                         "Check whether the article has been updated or corrected.",
                         "Treat unsupported claims cautiously."],
                        "Why this result? The model compares the text's language patterns with its training examples. It does not perform live fact-checking.")
                if confidence is not None: show_confidence(confidence)
                st.warning("Important: This is a text-classification prediction, not a fact-check. A true story can be misclassified, and a false story can sound credible.")
            except Exception as e:
                st.error(f"Prediction error: {e}")


# ---------------------- PLANT PAGE ----------------------
elif choice == "Plant Disease Detection":
    st.header("🌱 Plant Disease Detection")
    st.write("Upload a clear image of one plant leaf.")
    uploaded = st.file_uploader("Upload Plant Leaf Image",type=["jpg","jpeg","png"])
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image,caption="Uploaded Plant Leaf",use_container_width=True)
            if st.button("🌿 Detect Plant Disease"):
                arr = np.asarray(image.resize((224,224)),dtype=np.float32)[None,...]
                probs = plant_model.predict(arr,verbose=0)[0]
                idx = int(np.argmax(probs))
                confidence = float(np.max(probs)*100)
                if idx >= len(PLANT_LABELS):
                    st.error(f"Model class index {idx} is outside the {len(PLANT_LABELS)} available labels. Please check the exact class_names order used during training.")
                else:
                    raw = PLANT_LABELS[idx]
                    name = raw.replace("___"," — ").replace("_"," ").replace("(","").replace(")","")
                    explanation, actions = plant_guidance(raw)
                    show_result("🌱 Plant Detection Result",f"Predicted class: {name}",
                                explanation,actions,
                                f"Class index: {idx} | Model confidence: {confidence:.2f}%")
                    show_confidence(confidence)
                    if confidence < 60:
                        st.warning("Confidence is relatively low. Try a clearer photo in natural light and confirm the result with a plant specialist.")
                st.caption("Plant-care suggestions are general guidance, not a confirmed diagnosis. The label order must match the training notebook's class_names order.")
        except Exception as e:
            st.error(f"Image prediction error: {e}")


# ---------------------- FOOTER ----------------------
st.markdown("<hr><div class='footer'>✨ AURA-AI | Artificial Understanding, Recognition &amp; Analysis<br>Powered by Machine Learning and Deep Learning</div>",unsafe_allow_html=True)
