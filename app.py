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
                if confidence is not None: st.metric("Model confidence",f"{confidence:.2f}%")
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
                if confidence is not None: st.metric("Model confidence",f"{confidence:.2f}%")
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
                    st.metric("Model confidence",f"{confidence:.2f}%")
                    if confidence < 60:
                        st.warning("Confidence is relatively low. Try a clearer photo in natural light and confirm the result with a plant specialist.")
                st.caption("Plant-care suggestions are general guidance, not a confirmed diagnosis. The label order must match the training notebook's class_names order.")
        except Exception as e:
            st.error(f"Image prediction error: {e}")


# ---------------------- FOOTER ----------------------
st.markdown("<hr><div class='footer'>✨ AURA-AI | Artificial Understanding, Recognition &amp; Analysis<br>Powered by Machine Learning and Deep Learning</div>",unsafe_allow_html=True)
