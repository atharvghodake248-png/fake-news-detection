import streamlit as st
import joblib
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

# -----------------------------
# LOAD MODELS
# -----------------------------
tfidf_vectorizer = joblib.load("tfidf.pkl")
tfidf_model = joblib.load("tfidf_model.pkl")
bert_model = joblib.load("bert_model.pkl")

# -----------------------------
# LOAD REAL BERT ENCODER
# -----------------------------
device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
bert_encoder = AutoModel.from_pretrained("bert-base-uncased")
bert_encoder.eval()

# -----------------------------
# FUNCTION: BERT EMBEDDING
# -----------------------------
def get_bert_embedding(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = bert_encoder(**inputs)

    # CLS token embedding (768 features)
    return outputs.last_hidden_state[:, 0, :].numpy()

# -----------------------------
# UI
# -----------------------------
st.title("📰 Fake News Detection System (Final Hybrid AI)")

text = st.text_area("Enter News Article")

mode = st.radio(
    "Select Model",
    ["TF-IDF Model", "BERT Model", "HYBRID (balanced)"]
)

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_news(text, mode):

    # TF-IDF features (5000 dim)
    tfidf_vec = tfidf_vectorizer.transform([text])

    tfidf_pred = tfidf_model.predict_proba(tfidf_vec)[0][1]

    # BERT features (768 dim) ✅ FIXED
    bert_vec = get_bert_embedding(text)
    bert_pred = bert_model.predict_proba(bert_vec)[0][1]

    # FINAL LOGIC
    if mode == "TF-IDF Model":
        final = tfidf_pred

    elif mode == "BERT Model":
        final = bert_pred

    else:
        final = 0.25 * tfidf_pred + 0.75 * bert_pred

    label = "🟢 REAL NEWS" if final >= 0.5 else "🔴 FAKE NEWS"
    confidence = round(final * 100, 2)

    return label, confidence

# -----------------------------
# RUN
# -----------------------------
if st.button("Predict"):
    if text.strip() == "":
        st.warning("Please enter news text!")
    else:
        label, confidence = predict_news(text, mode)
        st.subheader(label)
        st.write("Confidence:", confidence, "%")